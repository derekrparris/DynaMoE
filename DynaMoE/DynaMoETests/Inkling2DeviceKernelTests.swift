//
//  Inkling2DeviceKernelTests.swift
//  DynaMoE
//
//  The Inkling 2 device graph's kernels, each against the HOST rule it ports
//  (`Inkling2Math`), not against a second GPU implementation: the host graph is
//  what matches the checkpoint's own Transformers reference, so a kernel that
//  agrees with it agrees with the model.
//
//  Two rules this file follows from the DeepSeek kernel tests:
//
//    * the host rule is the oracle for EVERY case, including a shape the
//      published checkpoint never takes -- a kernel only ever run at its
//      production shape is a kernel whose strides, bounds and tail handling are
//      unchecked;
//    * a fixture is chosen so a plausible bug FAILS. Wide ranges where a
//      narrow one passes is the pattern: a scale row read at the wrong stride
//      still passes a fixture whose bytes happen to be symmetric.
//

import Accelerate
import Metal
import XCTest
@testable import DynaMoE

final class Inkling2DeviceKernelTests: XCTestCase {

    private func environment() throws -> (MTLDevice, MTLLibrary, MTLCommandQueue) {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("No Metal GPU device")
        }
        guard let library = device.makeDefaultLibrary() else {
            throw XCTSkip("no default library")
        }
        guard let queue = device.makeCommandQueue() else {
            throw XCTSkip("no compute queue")
        }
        return (device, library, queue)
    }

    /// A deterministic, wide-ranging fixture: every value distinct and of both
    /// signs, so a swapped index or a dropped tap cannot cancel.
    private func values(_ count: Int, seed: Int = 1) -> [Float] {
        (0..<count).map { index in
            let mixed = (index &* 37 &+ seed &* 101) % 23
            let sign: Float = (index &+ seed) % 3 == 0 ? -1 : 1
            return sign * (Float(mixed) + 0.5) / 8
        }
    }

    private func buffer(_ device: MTLDevice, _ values: [Float]) throws -> MTLBuffer {
        try XCTUnwrap(
            device.makeBuffer(bytes: values, length: values.count * MemoryLayout<Float>.stride,
                              options: .storageModeShared),
            "could not make a buffer"
        )
    }

    private func buffer(_ device: MTLDevice, _ values: [UInt32]) throws -> MTLBuffer {
        try XCTUnwrap(
            device.makeBuffer(bytes: values, length: values.count * MemoryLayout<UInt32>.stride,
                              options: .storageModeShared),
            "could not make a buffer"
        )
    }

    /// A byte offset, which the bank kernels take as a `constant`: a tensor's
    /// offset inside a shard is not buffer-aligned.
    private func buffer(_ device: MTLDevice, _ values: [UInt64]) throws -> MTLBuffer {
        try XCTUnwrap(
            device.makeBuffer(bytes: values, length: values.count * MemoryLayout<UInt64>.stride,
                              options: .storageModeShared),
            "could not make a buffer"
        )
    }

    /// An INT8 KV row block, as `inkling_attention_int8_f32` reads it.
    private func bytes(_ device: MTLDevice, _ values: [Int8]) throws -> MTLBuffer {
        try XCTUnwrap(
            device.makeBuffer(bytes: values, length: values.count * MemoryLayout<Int8>.stride,
                              options: .storageModeShared),
            "could not make a byte buffer"
        )
    }

    /// FP16 scale bits, which the kernel binds as `device const half*`.
    private func bits(_ device: MTLDevice, _ values: [UInt16]) throws -> MTLBuffer {
        try XCTUnwrap(
            device.makeBuffer(bytes: values, length: values.count * MemoryLayout<UInt16>.stride,
                              options: .storageModeShared),
            "could not make a scale buffer"
        )
    }

    /// A one-byte `constant bool`.
    private func flag(_ device: MTLDevice, _ value: Bool) throws -> MTLBuffer {
        var byte = value ? UInt8(1) : UInt8(0)
        return try XCTUnwrap(
            device.makeBuffer(bytes: &byte, length: 1, options: .storageModeShared),
            "could not make a flag buffer"
        )
    }

    /// Dispatches a grid of THREADS (`dispatchThreads`) or of THREADGROUPS
    /// (`dispatchThreadgroups`). A kernel that indexes by
    /// `threadgroup_position_in_grid` needs the latter: with `dispatchThreads`
    /// and a grid narrower than one threadgroup, every thread sees group 0.
    private func run(
        _ name: String,
        threads: (Int, Int, Int),
        threadgroup: (Int, Int, Int),
        threadgroupMemory: Int = 0,
        byThreadgroup: Bool = false,
        encode: (MTLComputeCommandEncoder) -> Void
    ) throws {
        let (device, library, queue) = try environment()
        let pipeline = try XCTUnwrap(
            try device.makeComputePipelineState(function: XCTUnwrap(library.makeFunction(name: name))),
            "no pipeline for \(name)"
        )
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
        encoder.setComputePipelineState(pipeline)
        if threadgroupMemory > 0 { encoder.setThreadgroupMemoryLength(threadgroupMemory, index: 0) }
        encode(encoder)
        let grid = MTLSize(width: threads.0, height: threads.1, depth: threads.2)
        let perGroup = MTLSize(width: threadgroup.0, height: threadgroup.1, depth: threadgroup.2)
        if byThreadgroup {
            encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: perGroup)
        } else {
            encoder.dispatchThreads(grid, threadsPerThreadgroup: perGroup)
        }
        encoder.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if let error = commandBuffer.error { throw error }
    }

    private func read(_ buffer: MTLBuffer, _ count: Int) -> [Float] {
        Array(UnsafeBufferPointer(
            start: buffer.contents().bindMemory(to: Float.self, capacity: count), count: count
        ))
    }

    // MARK: Norms

    /// A weighted RMS norm at a width that is not a multiple of the threadgroup
    /// size, so the strided loops' tails run.
    func testTheWeightedNormMatchesTheHostRule() throws {
        let (device, _, _) = try environment()
        let width = 2304, rows = 2
        let input = values(rows * width)
        let gain = values(width, seed: 5)
        let inputBuffer = try buffer(device, input)
        // The gain is BF16 in the checkpoint, and the kernel reads it as stored
        // bytes at a constant offset (a tensor offset is not buffer-aligned), so
        // the fixture stages the BF16 encoding behind a leading pad and the host
        // rule multiplies by the same rounded values.
        let gainPad = 2
        var gainBytes = [UInt16](repeating: 0, count: gainPad)
        for value in gain {
            let bits = value.bitPattern
            // Round to nearest even, the same rounding the checkpoint's store did.
            let rounding = UInt32(0x7FFF) + ((bits >> 16) & 1)
            gainBytes.append(UInt16(truncatingIfNeeded: (bits + rounding) >> 16))
        }
        let gainBuffer = try XCTUnwrap(device.makeBuffer(
            bytes: gainBytes, length: gainBytes.count * MemoryLayout<UInt16>.stride, options: .storageModeShared
        ))
        let gainOffsetBuffer = try buffer(device, [UInt64(gainPad) * UInt64(MemoryLayout<UInt16>.stride)])
        let roundedGain = gainBytes.dropFirst(gainPad).map { Float(bitPattern: UInt32($0) << 16) }
        let outputBuffer = try buffer(device, [Float](repeating: 0, count: rows * width))
        let dimBuffer = try buffer(device, [UInt32(width)])
        let epsBuffer = try buffer(device, [Float(1e-6)])
        try run("inkling_rmsnorm_f32", threads: (rows, 1, 1), threadgroup: (128, 1, 1),
                threadgroupMemory: 32 * MemoryLayout<Float>.stride, byThreadgroup: true) { encoder in
            encoder.setBuffer(inputBuffer, offset: 0, index: 0)
            encoder.setBuffer(gainBuffer, offset: 0, index: 1)
            encoder.setBuffer(outputBuffer, offset: 0, index: 2)
            encoder.setBuffer(dimBuffer, offset: 0, index: 3)
            encoder.setBuffer(epsBuffer, offset: 0, index: 4)
            encoder.setBuffer(gainOffsetBuffer, offset: 0, index: 5)
        }
        let actual = read(outputBuffer, rows * width)
        for row in 0..<rows {
            let expected = Inkling2Math.rmsNorm(
                Array(input[(row * width)..<((row + 1) * width)]), gain: roundedGain, eps: 1e-6
            )
            for index in 0..<width {
                XCTAssertEqual(actual[row * width + index], expected[index], accuracy: 1e-5,
                               "row \(row) element \(index)")
            }
        }
    }

    /// The unweighted form, which the block read applies to every stack row.
    /// A gain-buffer variant of the weighted kernel would pass a fixture whose
    /// gain is all ones and fail here, so the two are separate kernels.
    func testTheUnweightedNormMatchesTheHostRule() throws {
        let (device, _, _) = try environment()
        let width = 100, rows = 3
        let input = values(rows * width, seed: 2)
        let inputBuffer = try buffer(device, input)
        let outputBuffer = try buffer(device, [Float](repeating: 0, count: rows * width))
        let dimBuffer = try buffer(device, [UInt32(width)])
        let epsBuffer = try buffer(device, [Float(1e-6)])
        try run("inkling_rmsnorm_no_gain_f32", threads: (rows, 1, 1), threadgroup: (64, 1, 1),
                threadgroupMemory: 32 * MemoryLayout<Float>.stride, byThreadgroup: true) { encoder in
            encoder.setBuffer(inputBuffer, offset: 0, index: 0)
            encoder.setBuffer(outputBuffer, offset: 0, index: 1)
            encoder.setBuffer(dimBuffer, offset: 0, index: 2)
            encoder.setBuffer(epsBuffer, offset: 0, index: 3)
        }
        let actual = read(outputBuffer, rows * width)
        for row in 0..<rows {
            let expected = Inkling2Math.rmsNorm(
                Array(input[(row * width)..<((row + 1) * width)]), eps: 1e-6
            )
            for index in 0..<width {
                XCTAssertEqual(actual[row * width + index], expected[index], accuracy: 1e-6,
                               "row \(row) element \(index)")
            }
        }
    }

    // MARK: Elementwise

    /// The softcapped SwiGLU. The softcaps are what make it Inkling's rather
    /// than a plain SwiGLU, so the fixture's values are large enough for both
    /// caps to bind (`tanh` saturates past ~4) and the case also checks a value
    /// where neither does.
    func testTheSoftcappedSwiGLUMatchesTheHostRule() throws {
        let (device, _, _) = try environment()
        let intermediate = 33
        var gateUp = values(intermediate, seed: 3)
        gateUp += values(intermediate, seed: 4).map { $0 * 12 }
        let gateUpBuffer = try buffer(device, gateUp)
        let outputBuffer = try buffer(device, [Float](repeating: 0, count: intermediate))
        let intermediateBuffer = try buffer(device, [UInt32(intermediate)])
        let gateCapBuffer = try buffer(device, [Float(4)])
        let upCapBuffer = try buffer(device, [Float(25)])
        try run("inkling_softcapped_swiglu_f32", threads: (intermediate, 1, 1), threadgroup: (64, 1, 1)) { encoder in
            encoder.setBuffer(gateUpBuffer, offset: 0, index: 0)
            encoder.setBuffer(outputBuffer, offset: 0, index: 1)
            encoder.setBuffer(intermediateBuffer, offset: 0, index: 2)
            encoder.setBuffer(gateCapBuffer, offset: 0, index: 3)
            encoder.setBuffer(upCapBuffer, offset: 0, index: 4)
        }
        let actual = read(outputBuffer, intermediate)
        for index in 0..<intermediate {
            let expected = Inkling2Math.softcappedSwiGLU(
                gate: gateUp[index], up: gateUp[intermediate + index],
                gateSoftcap: 4, upSoftcap: 25
            )
            // 1e-4: the values reach ~25, where one FP32 ulp is ~2e-6, and
            // tanh's GPU and libm forms differ in the last couple of ulps.
            XCTAssertEqual(actual[index], expected, accuracy: 1e-4, "element \(index)")
        }
        // Both caps actually bound something in this fixture, so the case is
        // not passing on a straight-through path.
        XCTAssertGreaterThan(abs(gateUp[intermediate...].max() ?? 0), 25)
    }

    /// The static short convolution at a kernel shorter than its history, so
    /// both the `age == 0` branch and a saturated history run.
    func testTheShortConvolutionMatchesTheHostRule() throws {
        let (device, _, _) = try environment()
        let channels = 7, tapCount = 4, historyRows = 3
        let current = values(channels, seed: 6)
        let history = values(historyRows * channels, seed: 7)
        let taps = values(channels * tapCount, seed: 8)
        let currentBuffer = try buffer(device, current)
        let historyBuffer = try buffer(device, history)
        let tapsBuffer = try buffer(device, taps)
        let outputBuffer = try buffer(device, [Float](repeating: 0, count: channels))
        let channelsBuffer = try buffer(device, [UInt32(channels)])
        let tapsCountBuffer = try buffer(device, [UInt32(tapCount)])
        let historyRowsBuffer = try buffer(device, [UInt32(historyRows)])
        // Zero depth is the LINEAR form: the buffer holds `historyRows`
        // consecutive rows from row 0, which is what the staged copy is.
        let historyBaseBuffer = try buffer(device, [UInt32(0)])
        let historyDepthBuffer = try buffer(device, [UInt32(0)])
        try run("inkling_short_conv_f32", threads: (channels, 1, 1), threadgroup: (32, 1, 1)) { encoder in
            encoder.setBuffer(currentBuffer, offset: 0, index: 0)
            encoder.setBuffer(historyBuffer, offset: 0, index: 1)
            encoder.setBuffer(tapsBuffer, offset: 0, index: 2)
            encoder.setBuffer(outputBuffer, offset: 0, index: 3)
            encoder.setBuffer(channelsBuffer, offset: 0, index: 4)
            encoder.setBuffer(tapsCountBuffer, offset: 0, index: 5)
            encoder.setBuffer(historyRowsBuffer, offset: 0, index: 6)
            encoder.setBuffer(historyBaseBuffer, offset: 0, index: 7)
            encoder.setBuffer(historyDepthBuffer, offset: 0, index: 8)
        }
        let actual = read(outputBuffer, channels)
        // The host primitive takes BACKWARD-DISTANCE taps; the kernel reads the
        // stored conv1d order, so the host call reverses -- the same reversal
        // the forward does at its call site.
        for channel in 0..<channels {
            let channelHistory = (0..<historyRows).map { history[$0 * channels + channel] }
            let channelTaps = (0..<tapCount).map { taps[channel * tapCount + tapCount - 1 - $0] }
            let expected = Inkling2Math.staticShortConvolution(
                current: current[channel], history: channelHistory, weights: channelTaps
            )
            XCTAssertEqual(actual[channel], expected, accuracy: 1e-6, "channel \(channel)")
        }
    }

    /// The DYNAMIC short convolution, which only full-attention layers run.
    ///
    /// Its two tap sets are indexed differently from the static kernel's, and
    /// reading it as that kernel was the bug that left every local layer exact
    /// and the first full one 5.6e-2 off: `static_weight` is `[kernel][channel]`
    /// with index 0 the CURRENT token, and `weight_proj`'s rows are
    /// `[head][lag]`. A channel-major read transposes the static taps and a
    /// current-first pairing reverses both sets, so this fixture's per-channel
    /// and per-tap values are distinct.
    func testTheDynamicShortConvolutionMatchesTheHostRule() throws {
        let (device, _, _) = try environment()
        let headDim = 3, heads = 2, channels = headDim * heads
        let tapCount = 4, historyRows = 3
        let current = values(channels, seed: 31)
        let history = values(historyRows * channels, seed: 32)
        let staticTaps = values(tapCount * channels, seed: 33)
        let dynamicTaps = values(heads * tapCount, seed: 34)
        let currentBuffer = try buffer(device, current)
        let historyBuffer = try buffer(device, history)
        let staticBuffer = try buffer(device, staticTaps)
        let dynamicBuffer = try buffer(device, dynamicTaps)
        let outputBuffer = try buffer(device, [Float](repeating: 0, count: channels))
        let channelsBuffer = try buffer(device, [UInt32(channels)])
        let tapsCountBuffer = try buffer(device, [UInt32(tapCount)])
        let historyRowsBuffer = try buffer(device, [UInt32(historyRows)])
        let headDimBuffer = try buffer(device, [UInt32(headDim)])
        let historyBaseBuffer = try buffer(device, [UInt32(0)])
        let historyDepthBuffer = try buffer(device, [UInt32(0)])
        try run("inkling_dynamic_conv_f32", threads: (channels, 1, 1), threadgroup: (32, 1, 1)) { encoder in
            encoder.setBuffer(currentBuffer, offset: 0, index: 0)
            encoder.setBuffer(historyBuffer, offset: 0, index: 1)
            encoder.setBuffer(staticBuffer, offset: 0, index: 2)
            encoder.setBuffer(dynamicBuffer, offset: 0, index: 3)
            encoder.setBuffer(outputBuffer, offset: 0, index: 4)
            encoder.setBuffer(channelsBuffer, offset: 0, index: 5)
            encoder.setBuffer(tapsCountBuffer, offset: 0, index: 6)
            encoder.setBuffer(historyRowsBuffer, offset: 0, index: 7)
            encoder.setBuffer(headDimBuffer, offset: 0, index: 8)
            encoder.setBuffer(historyBaseBuffer, offset: 0, index: 9)
            encoder.setBuffer(historyDepthBuffer, offset: 0, index: 10)
        }
        let actual = read(outputBuffer, channels)
        for channel in 0..<channels {
            let head = channel / headDim
            let channelHistory = (0..<historyRows).map { history[$0 * channels + channel] }
            let expected = Inkling2Math.dynamicShortConvolution(
                current: current[channel],
                history: channelHistory,
                staticWeights: (0..<tapCount).map { staticTaps[$0 * channels + channel] },
                dynamicWeights: (0..<tapCount).map { dynamicTaps[head * tapCount + $0] }
            )
            XCTAssertEqual(actual[channel], expected, accuracy: 1e-6, "channel \(channel)")
        }
    }

    /// Both short convolutions read a ROTATED history as the host's push does.
    ///
    /// The device mirror is a ring: the oldest retained row sits at
    /// `historyBase` and a chronological row wraps at `historyDepth`. Binding
    /// the base as a buffer OFFSET instead read a wrapped ring linearly -- one
    /// row past the mirror's last slot -- which agreed with the walk for the
    /// three positions a depth-3 history stays linear and parted company at the
    /// fourth. The fixture is four pushes into a depth-3 ring, so the base is 1
    /// and one row has wrapped; the slot order below is the ring's, NOT the
    /// chronology's, which is the whole point.
    func testTheShortConvolutionsWrapARotatedHistoryLikeTheHostPush() throws {
        let (device, _, _) = try environment()
        let channels = 7, tapCount = 4, depth = 3
        let pushed = (0..<4).map { values(channels, seed: 40 + $0) }
        // After four pushes into three slots: slot 0 holds push 3 (the wrap),
        // slot 1 holds push 1, slot 2 holds push 2. Chronology is 1, 2, 3.
        let ring = pushed[3] + pushed[1] + pushed[2]
        let chronological = (0..<depth).map { pushed[$0 + 1] }
        let baseRow = 1
        let current = values(channels, seed: 50)
        let currentBuffer = try buffer(device, current)
        let ringBuffer = try buffer(device, ring)
        let outputBuffer = try buffer(device, [Float](repeating: 0, count: channels))
        let channelsBuffer = try buffer(device, [UInt32(channels)])
        let tapsCountBuffer = try buffer(device, [UInt32(tapCount)])
        let historyRowsBuffer = try buffer(device, [UInt32(depth)])
        let historyBaseBuffer = try buffer(device, [UInt32(baseRow)])
        let historyDepthBuffer = try buffer(device, [UInt32(depth)])

        let taps = values(channels * tapCount, seed: 51)
        let tapsBuffer = try buffer(device, taps)
        try run("inkling_short_conv_f32", threads: (channels, 1, 1), threadgroup: (32, 1, 1)) { encoder in
            encoder.setBuffer(currentBuffer, offset: 0, index: 0)
            encoder.setBuffer(ringBuffer, offset: 0, index: 1)
            encoder.setBuffer(tapsBuffer, offset: 0, index: 2)
            encoder.setBuffer(outputBuffer, offset: 0, index: 3)
            encoder.setBuffer(channelsBuffer, offset: 0, index: 4)
            encoder.setBuffer(tapsCountBuffer, offset: 0, index: 5)
            encoder.setBuffer(historyRowsBuffer, offset: 0, index: 6)
            encoder.setBuffer(historyBaseBuffer, offset: 0, index: 7)
            encoder.setBuffer(historyDepthBuffer, offset: 0, index: 8)
        }
        let staticActual = read(outputBuffer, channels)
        for channel in 0..<channels {
            let channelHistory = chronological.map { $0[channel] }
            let channelTaps = (0..<tapCount).map { taps[channel * tapCount + tapCount - 1 - $0] }
            let expected = Inkling2Math.staticShortConvolution(
                current: current[channel], history: channelHistory, weights: channelTaps
            )
            XCTAssertEqual(
                staticActual[channel], expected, accuracy: 1e-6,
                "static channel \(channel) on a wrapped ring"
            )
            // The linear reading of the same bytes is a DIFFERENT answer, so the
            // case cannot pass by the wrap being a no-op at this base.
            let linear = Inkling2Math.staticShortConvolution(
                current: current[channel], history: (0..<depth).map { ring[$0 * channels + channel] },
                weights: channelTaps
            )
            XCTAssertNotEqual(expected, linear, "channel \(channel) must distinguish the two reads")
        }

        let headDim = 1, heads = channels
        let staticTaps = values(tapCount * channels, seed: 52)
        let dynamicTaps = values(heads * tapCount, seed: 53)
        let staticBuffer = try buffer(device, staticTaps)
        let dynamicBuffer = try buffer(device, dynamicTaps)
        let headDimBuffer = try buffer(device, [UInt32(headDim)])
        try run("inkling_dynamic_conv_f32", threads: (channels, 1, 1), threadgroup: (32, 1, 1)) { encoder in
            encoder.setBuffer(currentBuffer, offset: 0, index: 0)
            encoder.setBuffer(ringBuffer, offset: 0, index: 1)
            encoder.setBuffer(staticBuffer, offset: 0, index: 2)
            encoder.setBuffer(dynamicBuffer, offset: 0, index: 3)
            encoder.setBuffer(outputBuffer, offset: 0, index: 4)
            encoder.setBuffer(channelsBuffer, offset: 0, index: 5)
            encoder.setBuffer(tapsCountBuffer, offset: 0, index: 6)
            encoder.setBuffer(historyRowsBuffer, offset: 0, index: 7)
            encoder.setBuffer(headDimBuffer, offset: 0, index: 8)
            encoder.setBuffer(historyBaseBuffer, offset: 0, index: 9)
            encoder.setBuffer(historyDepthBuffer, offset: 0, index: 10)
        }
        let dynamicActual = read(outputBuffer, channels)
        for channel in 0..<channels {
            let head = channel / headDim
            let expected = Inkling2Math.dynamicShortConvolution(
                current: current[channel],
                history: chronological.map { $0[channel] },
                staticWeights: (0..<tapCount).map { staticTaps[$0 * channels + channel] },
                dynamicWeights: (0..<tapCount).map { dynamicTaps[head * tapCount + $0] }
            )
            XCTAssertEqual(
                dynamicActual[channel], expected, accuracy: 1e-6,
                "dynamic channel \(channel) on a wrapped ring"
            )
        }
    }

    /// The message gate, at a width that is not a multiple of the threadgroup.
    func testTheMessageGateMatchesTheHostRule() throws {
        let (device, _, _) = try environment()
        let width = 69
        let current = values(width, seed: 9)
        let message = values(width, seed: 10)
        let forget = values(width, seed: 11)
        let gain = values(width, seed: 12)
        let buffers = try [current, message, forget, gain].map { try buffer(device, $0) }
        let outputBuffer = try buffer(device, [Float](repeating: 0, count: width))
        let widthBuffer = try buffer(device, [UInt32(width)])
        try run("inkling_message_gate_f32", threads: (width, 1, 1), threadgroup: (32, 1, 1)) { encoder in
            for (index, b) in buffers.enumerated() { encoder.setBuffer(b, offset: 0, index: index) }
            encoder.setBuffer(outputBuffer, offset: 0, index: 4)
            encoder.setBuffer(widthBuffer, offset: 0, index: 5)
        }
        let actual = read(outputBuffer, width)
        let expected = Inkling2Math.messageGate(current: current, message: message, forget: forget, gain: gain)
        for index in 0..<width {
            XCTAssertEqual(actual[index], expected[index], accuracy: 1e-6, "element \(index)")
        }
    }

    // MARK: Attention

    /// The relative-bias/sink attention against the host rule, at a shape with
    /// grouped KV heads (2 query heads per KV head), a window start past zero
    /// and a row count past `extent` so the bias is zeroed on the oldest rows.
    /// The relative vector and bank are wide-ranging, so a bias applied to the
    /// wrong row or with the wrong distance cannot cancel.
    func testTheRelativeBiasSinkAttentionMatchesTheHostRule() throws {
        let (device, _, _) = try environment()
        let heads = 4, groups = 2, headDim = 16, kvHeads = heads / groups
        let kvWidth = kvHeads * headDim
        let keyRows = 12, windowStart = 7, position = 15, dRel = 4, extent = 8
        let query = values(heads * headDim, seed: 21)
        let keys = values(keyRows * kvWidth, seed: 22)
        let vals = values(keyRows * kvWidth, seed: 23)
        let relative = values(heads * dRel, seed: 24)
        let bank = values(dRel * extent, seed: 25)
        let sink = values(heads, seed: 26)

        let queryBuffer = try buffer(device, query)
        let keyBuffer = try buffer(device, keys)
        let valueBuffer = try buffer(device, vals)
        let relativeBuffer = try buffer(device, relative)
        let bankBuffer = try buffer(device, bank)
        let sinkBuffer = try buffer(device, sink)
        let outputBuffer = try buffer(device, [Float](repeating: 0, count: heads * headDim))
        let scalars: [UInt32] = [UInt32(heads), UInt32(groups), UInt32(headDim), UInt32(kvWidth),
                                UInt32(keyRows), UInt32(windowStart), UInt32(position),
                                UInt32(dRel), UInt32(extent)]
        let scalarBuffers = try scalars.enumerated().map { index, value in
            try buffer(device, [value])
        }
        try run("inkling_attention_f32", threads: (heads, 1, 1), threadgroup: (32, 1, 1),
                threadgroupMemory: (32 + keyRows) * MemoryLayout<Float>.stride,
                byThreadgroup: true) { encoder in
            encoder.setBuffer(queryBuffer, offset: 0, index: 0)
            encoder.setBuffer(keyBuffer, offset: 0, index: 1)
            encoder.setBuffer(valueBuffer, offset: 0, index: 2)
            encoder.setBuffer(relativeBuffer, offset: 0, index: 3)
            encoder.setBuffer(bankBuffer, offset: 0, index: 4)
            encoder.setBuffer(sinkBuffer, offset: 0, index: 5)
            encoder.setBuffer(outputBuffer, offset: 0, index: 6)
            for (index, b) in scalarBuffers.enumerated() { encoder.setBuffer(b, offset: 0, index: 7 + index) }
        }
        let actual = read(outputBuffer, heads * headDim)

        // The host rule, written from Inkling2Forward.attention's own lines.
        var expected = [Float](repeating: 0, count: heads * headDim)
        for head in 0..<heads {
            let kvHead = head / groups
            let q = Array(query[(head * headDim)..<((head + 1) * headDim)])
            var scores = [Float](repeating: 0, count: keyRows)
            for row in 0..<keyRows {
                var dot: Float = 0
                for d in 0..<headDim { dot += q[d] * keys[row * kvWidth + kvHead * headDim + d] }
                let distance = position - (windowStart + row)
                var bias: Float = 0
                if distance >= 0 && distance < extent {
                    for r in 0..<dRel { bias += relative[head * dRel + r] * bank[r * extent + distance] }
                }
                scores[row] = dot / Float(headDim).squareRoot() + bias
            }
            var combined = scores
            combined.append(sink[head])
            let maximum = combined.max() ?? 0
            let exponentials = combined.map { exp($0 - maximum) }
            let denominator = exponentials.reduce(0, +)
            for row in 0..<keyRows {
                let weight = exponentials[row] / denominator
                for d in 0..<headDim {
                    expected[head * headDim + d] += weight * vals[row * kvWidth + kvHead * headDim + d]
                }
            }
        }
        for index in 0..<(heads * headDim) {
            XCTAssertEqual(actual[index], expected[index], accuracy: 2e-5, "element \(index)")
        }
        // The fixture really does exercise both branches: some rows inside the
        // extent and some zeroed outside it.
        XCTAssertGreaterThan(position, windowStart + 0)
        XCTAssertLessThan(position - (windowStart + Int(keyRows) - 1), 0)
    }

    // MARK: What a long visit's attention costs, and what splitting its rows buys

    /// The full-attention visit is the only per-position cost that grows with
    /// context length: slice 30's cost curve put the eight full visits at
    /// ~0.75 GFLOP/position at 7,680 rows and named them, not the KV staging
    /// copy, as the growth term. The shipped kernel gives each visit 24
    /// threadgroups of 32 lanes -- 768 lanes -- and walks its rows serially, so
    /// every one of ~8,192 rows pays a warp reduction and three barriers before
    /// the next row starts.
    ///
    /// This case prices that shape at the published geometry and runs the
    /// shipped split-K pair (`inkling_attention_split_f32` +
    /// `inkling_attention_split_combine_f32`) over the same rows, so "split the
    /// rows" gets a number and a parity check instead of an argument. The
    /// single-threadgroup kernel is the oracle: it is what the split replaced,
    /// so a disagreement here is a defect in the split and not a tolerance
    /// question about the model.
    ///
    /// No checkpoint is touched. The geometry is the published one (24 query
    /// heads over 8 KV heads, 128-wide heads, 16 relative taps, a 1,024-row
    /// bias extent); the data is synthetic and wide-ranging, so a wrong stride
    /// or a dropped tap cannot cancel. Timing is printed, never asserted: it is
    /// machine-dependent, while parity and finiteness are not.
    func testWhatSplittingALongVisitRowsCostsAndWhetherItAgrees() throws {
        let (device, library, queue) = try environment()
        let heads = 24, kvHeads = 8, headDim = 128
        let groups = heads / kvHeads
        let kvWidth = kvHeads * headDim
        let dRel = 16, extent = 1_024
        let shippedPipeline = try XCTUnwrap(
            try device.makeComputePipelineState(
                function: XCTUnwrap(library.makeFunction(name: "inkling_attention_f32"))
            )
        )
        // The split is the app's own kernel pair, not a copy: the case measures
        // what ships against the single-threadgroup kernel it replaced.
        let splitPipeline = try XCTUnwrap(
            try device.makeComputePipelineState(
                function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_f32"))
            )
        )
        let combinePipeline = try XCTUnwrap(
            try device.makeComputePipelineState(
                function: XCTUnwrap(
                    library.makeFunction(name: "inkling_attention_split_combine_f32")
                )
            )
        )

        let lanes = heads * shippedPipeline.threadExecutionWidth
        print(
            "inkling2 attention shape: \(heads) threadgroups x "
                + "\(shippedPipeline.threadExecutionWidth) lanes = \(lanes) lanes; "
                + "threadgroup memory \(device.maxThreadgroupMemoryLength) B admits "
                + "\(device.maxThreadgroupMemoryLength / MemoryLayout<Float>.stride - 32) score rows"
        )

        func scalars(_ values: [UInt32]) throws -> [MTLBuffer] {
            try values.map { value in try buffer(device, [value]) }
        }
        func gpuMilliseconds(_ commandBuffer: MTLCommandBuffer, cpu: Double) -> Double {
            let device = commandBuffer.gpuEndTime - commandBuffer.gpuStartTime
            return device > 0 ? device * 1_000 : cpu
        }

        // The query, relative vector, bank and sink are the same at every arm;
        // only the KV rows and the position grow, which is the axis the cost
        // curve is about.
        let query = try buffer(device, values(heads * headDim, seed: 21))
        let relative = try buffer(device, values(heads * dRel, seed: 24))
        let bank = try buffer(device, values(dRel * extent, seed: 25))
        let sink = try buffer(device, values(heads, seed: 26))
        var dumpFlag = false
        let dumpsScores = try XCTUnwrap(
            device.makeBuffer(bytes: &dumpFlag, length: MemoryLayout<Bool>.stride,
                              options: .storageModeShared)
        )

        /// One arm of the shipped kernel: `rows` KV rows at `position = rows - 1`,
        /// which puts the newest 1,024 rows inside the bias extent and every
        /// older row outside it -- the production shape of a full visit.
        func shipped(
            rows: Int, keys: MTLBuffer, vals: MTLBuffer, rounds: Int = 5
        ) throws -> (millis: Double, output: [Float]) {
            let output = try buffer(device, [Float](repeating: 0, count: heads * headDim))
            let scoreDump = try buffer(device, [Float](repeating: 0, count: rows))
            let constants = try scalars([
                UInt32(heads), UInt32(groups), UInt32(headDim), UInt32(kvWidth), UInt32(rows),
                UInt32(0), UInt32(rows - 1), UInt32(dRel), UInt32(extent)
            ])
            var best = Double.greatestFiniteMagnitude
            var result: [Float] = []
            for round in 0..<rounds {
                let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                encoder.setComputePipelineState(shippedPipeline)
                encoder.setThreadgroupMemoryLength(
                    (32 + rows) * MemoryLayout<Float>.stride, index: 0
                )
                encoder.setBuffer(query, offset: 0, index: 0)
                encoder.setBuffer(keys, offset: 0, index: 1)
                encoder.setBuffer(vals, offset: 0, index: 2)
                encoder.setBuffer(relative, offset: 0, index: 3)
                encoder.setBuffer(bank, offset: 0, index: 4)
                encoder.setBuffer(sink, offset: 0, index: 5)
                encoder.setBuffer(output, offset: 0, index: 6)
                for (index, constant) in constants.enumerated() {
                    encoder.setBuffer(constant, offset: 0, index: 7 + index)
                }
                encoder.setBuffer(scoreDump, offset: 0, index: 16)
                encoder.setBuffer(dumpsScores, offset: 0, index: 17)
                encoder.dispatchThreadgroups(
                    MTLSize(width: heads, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(
                        width: shippedPipeline.threadExecutionWidth, height: 1, depth: 1
                    )
                )
                encoder.endEncoding()
                let began = DispatchTime.now().uptimeNanoseconds
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                if let error = commandBuffer.error { throw error }
                let cpu = Double(DispatchTime.now().uptimeNanoseconds - began) / 1_000_000
                if round > 0 { best = min(best, gpuMilliseconds(commandBuffer, cpu: cpu)) }
                result = read(output, heads * headDim)
            }
            return (best, result)
        }

        /// The same rows as `splits` threadgroups per head plus a combine pass.
        func split(
            rows: Int, keys: MTLBuffer, vals: MTLBuffer, splits: Int, rounds: Int = 5,
            ringSlot: UInt32 = 0, ringSlots: UInt32 = 0
        ) throws -> (millis: Double, output: [Float]) {
            let chunk = (rows + splits - 1) / splits
            let output = try buffer(device, [Float](repeating: 0, count: heads * headDim))
            let stride = headDim + 2
            let partials = try buffer(
                device, [Float](repeating: 0, count: splits * heads * stride)
            )
            let scoreDump = try buffer(device, [Float](repeating: 0, count: rows))
            let constants = try scalars([
                UInt32(heads), UInt32(groups), UInt32(headDim), UInt32(kvWidth), UInt32(rows),
                UInt32(0), UInt32(rows - 1), UInt32(dRel), UInt32(extent),
                UInt32(chunk), UInt32(splits)
            ])
            let ringConstants = try scalars([ringSlot, ringSlots])
            let combineConstants = try scalars([UInt32(heads), UInt32(headDim), UInt32(splits)])
            var best = Double.greatestFiniteMagnitude
            var result: [Float] = []
            for round in 0..<rounds {
                let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                encoder.setComputePipelineState(splitPipeline)
                encoder.setBuffer(query, offset: 0, index: 0)
                encoder.setBuffer(keys, offset: 0, index: 1)
                encoder.setBuffer(vals, offset: 0, index: 2)
                encoder.setBuffer(relative, offset: 0, index: 3)
                encoder.setBuffer(bank, offset: 0, index: 4)
                encoder.setBuffer(sink, offset: 0, index: 5)
                encoder.setBuffer(partials, offset: 0, index: 6)
                for (index, constant) in constants.enumerated() {
                    encoder.setBuffer(constant, offset: 0, index: 7 + index)
                }
                encoder.setBuffer(scoreDump, offset: 0, index: 18)
                encoder.setBuffer(dumpsScores, offset: 0, index: 19)
                for (index, constant) in ringConstants.enumerated() {
                    encoder.setBuffer(constant, offset: 0, index: 20 + index)
                }
                encoder.setThreadgroupMemoryLength(
                    (32 + chunk) * MemoryLayout<Float>.stride, index: 0
                )
                encoder.dispatchThreadgroups(
                    MTLSize(width: heads * splits, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(
                        width: splitPipeline.threadExecutionWidth, height: 1, depth: 1
                    )
                )
                encoder.endEncoding()

                let combiner = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                combiner.setComputePipelineState(combinePipeline)
                combiner.setBuffer(partials, offset: 0, index: 0)
                combiner.setBuffer(output, offset: 0, index: 1)
                for (index, constant) in combineConstants.enumerated() {
                    combiner.setBuffer(constant, offset: 0, index: 2 + index)
                }
                combiner.dispatchThreadgroups(
                    MTLSize(width: heads, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(
                        width: combinePipeline.threadExecutionWidth, height: 1, depth: 1
                    )
                )
                combiner.endEncoding()

                let began = DispatchTime.now().uptimeNanoseconds
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                if let error = commandBuffer.error { throw error }
                let cpu = Double(DispatchTime.now().uptimeNanoseconds - began) / 1_000_000
                if round > 0 { best = min(best, gpuMilliseconds(commandBuffer, cpu: cpu)) }
                result = read(output, heads * headDim)
            }
            return (best, result)
        }

        func disagreement(_ left: [Float], _ right: [Float]) -> (abs: Float, relative: Float) {
            var worstAbs: Float = 0
            var scale: Float = 0
            for index in 0..<left.count {
                worstAbs = max(worstAbs, abs(left[index] - right[index]))
                scale = max(scale, abs(left[index]))
            }
            return (worstAbs, scale > 0 ? worstAbs / scale : worstAbs)
        }

        // The published row counts: the window, a mid length, and the log-scale
        // floor -- the last is the arm slice 30's cost curve is about. The KV
        // rows are built once per arm and both kernels read the same buffers,
        // so the comparison is the shape and not the data.
        for rows in [1_024, 4_096, 8_192] {
            let keys = try buffer(device, values(rows * kvWidth, seed: 22))
            let vals = try buffer(device, values(rows * kvWidth, seed: 23))
            let baseline = try shipped(rows: rows, keys: keys, vals: vals)
            for value in baseline.output {
                XCTAssertTrue(value.isFinite, "\(rows) rows: shipped output must be finite")
            }
            let useful = Double(rows * heads * 4 * headDim) / 1e9   // dot + fold, both 2*headDim
            print(
                String(
                    format: "inkling2 attention shipped: %5d rows  %8.3f ms  %6.2f GFLOP/s",
                    rows, baseline.millis, useful / (baseline.millis / 1_000)
                )
            )
            for splits in [1, 4, 8, 16, 32, 64, 128] {
                let candidate = try split(rows: rows, keys: keys, vals: vals, splits: splits)
                for value in candidate.output {
                    XCTAssertTrue(value.isFinite, "\(rows)/\(splits): split output must be finite")
                }
                let delta = disagreement(baseline.output, candidate.output)
                print(
                    String(
                        format: "inkling2 attention split:   %5d rows  %8.3f ms  %5.2fx  "
                            + "%6.2f GFLOP/s  splits %2d (chunk %4d)  |diff| %.2e rel %.2e",
                        rows, candidate.millis, baseline.millis / candidate.millis,
                        useful / (candidate.millis / 1_000), splits,
                        (rows + splits - 1) / splits, delta.abs, delta.relative
                    )
                )
                // Parity is the assertion: the combination is the shipped
                // expression associated differently, so the bar is the measured
                // reassociation, not bit equality.
                XCTAssertLessThan(
                    delta.abs, 1e-4, "\(rows) rows, \(splits) splits: \(delta.abs) absolute"
                )
                XCTAssertLessThan(
                    delta.relative, 1e-5, "\(rows) rows, \(splits) splits: \(delta.relative) relative"
                )
            }
        }
    }

    // MARK: Sharing one KV head's rows across its query group

    /// The published grouping is three query heads per KV head, for BOTH the
    /// sliding and the full visit (24 over 8, `swa_*` the same).
    ///
    /// `inkling_attention_split_f32` gives every (query head, split) its own
    /// threadgroup, so the three heads that share a KV head each read the same
    /// key and value rows: a 1,024-row window is 8.4 MB of KV, read three times
    /// = 25.2 MB a visit. `inkling_attention_split_group_f32` gives a (KV head,
    /// split) pair one threadgroup and scores all three of the group's heads
    /// from one pass over those rows.
    ///
    /// What makes that safe is that nothing about a head is shared downstream:
    /// each keeps its own query, its own relative vector, its own softmax
    /// statistics and its own slot in `partials`, so the combine pass is
    /// untouched. This case pins the grouped kernel against the per-head one the
    /// app ships -- same rows, same splits, same partial layout, same combine --
    /// and it asserts BIT equality, because the arithmetic per head is the same
    /// expression in the same order (only the three dots of a row share a
    /// reduction round).
    ///
    /// No checkpoint, well under a second. The fixture is wide-ranging, so a
    /// head that read a sibling's query, a sibling's relative vector or a
    /// sibling's partial cannot cancel out.
    func testTheGroupedAttentionMatchesThePerHeadKernel() throws {
        let (device, library, queue) = try environment()
        let heads = 24, kvHeads = 8, headDim = 128
        let groups = heads / kvHeads
        XCTAssertEqual(groups, 3, "the grouped kernel is the published grouping only")
        let kvWidth = kvHeads * headDim
        let dRel = 16, extent = 1_024
        let splitPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_f32"))))
        let groupPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_group_f32"))))
        let combinePipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_combine_f32"))))
        let query = try buffer(device, values(heads * headDim, seed: 51))
        let relative = try buffer(device, values(heads * dRel, seed: 52))
        let bank = try buffer(device, values(dRel * extent, seed: 53))
        let sink = try buffer(device, values(heads, seed: 54))
        let dumps = try flag(device, false)

        /// One complete pair: the split kernel (or its grouped twin), then the
        /// combine the app runs after it.
        ///
        /// `chunk` is the ceiling of rows over splits, which is the relation
        /// `Inkling2AttentionSplit.plan` produces; a caller-chosen `splits` can
        /// violate the invariant that keeps every split's first row inside the
        /// keys, so this asserts it rather than letting a split publish nothing.
        func attention(
            rows: Int, splits: Int, keys: MTLBuffer, vals: MTLBuffer,
            ringSlot: UInt32, ringSlots: UInt32, grouped: Bool
        ) throws -> [Float] {
            let chunk = (rows + splits - 1) / splits
            XCTAssertLessThan((splits - 1) * chunk, rows, "every split must own a row")
            let output = try buffer(device, [Float](repeating: 0, count: heads * headDim))
            let partials = try buffer(
                device, [Float](repeating: 0, count: splits * heads * (headDim + 2)))
            let scoreDump = try buffer(device, [Float](repeating: 0, count: rows))
            let core = try [
                UInt32(heads), UInt32(groups), UInt32(headDim), UInt32(kvWidth),
                UInt32(rows), UInt32(0), UInt32(rows - 1), UInt32(dRel),
                UInt32(extent), UInt32(chunk), UInt32(splits)
            ].map { try buffer(device, [$0]) }
            let ring = try [ringSlot, ringSlots].map { try buffer(device, [$0]) }
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            encoder.setComputePipelineState(grouped ? groupPipeline : splitPipeline)
            encoder.setBuffer(query, offset: 0, index: 0)
            encoder.setBuffer(keys, offset: 0, index: 1)
            encoder.setBuffer(vals, offset: 0, index: 2)
            encoder.setBuffer(relative, offset: 0, index: 3)
            encoder.setBuffer(bank, offset: 0, index: 4)
            encoder.setBuffer(sink, offset: 0, index: 5)
            encoder.setBuffer(partials, offset: 0, index: 6)
            for (index, constant) in core.enumerated() {
                encoder.setBuffer(constant, offset: 0, index: 7 + index)
            }
            if grouped {
                encoder.setBuffer(try buffer(device, [UInt32(kvHeads)]), offset: 0, index: 18)
                encoder.setBuffer(scoreDump, offset: 0, index: 19)
                encoder.setBuffer(dumps, offset: 0, index: 20)
                encoder.setBuffer(ring[0], offset: 0, index: 21)
                encoder.setBuffer(ring[1], offset: 0, index: 22)
                encoder.setThreadgroupMemoryLength(
                    (32 + 3 * chunk) * MemoryLayout<Float>.stride, index: 0)
                encoder.dispatchThreadgroups(
                    MTLSize(width: kvHeads * splits, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            } else {
                encoder.setBuffer(scoreDump, offset: 0, index: 18)
                encoder.setBuffer(dumps, offset: 0, index: 19)
                encoder.setBuffer(ring[0], offset: 0, index: 20)
                encoder.setBuffer(ring[1], offset: 0, index: 21)
                encoder.setThreadgroupMemoryLength(
                    (32 + chunk) * MemoryLayout<Float>.stride, index: 0)
                encoder.dispatchThreadgroups(
                    MTLSize(width: heads * splits, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            }
            encoder.endEncoding()

            let combiner = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            combiner.setComputePipelineState(combinePipeline)
            combiner.setBuffer(partials, offset: 0, index: 0)
            combiner.setBuffer(output, offset: 0, index: 1)
            for (index, value) in [
                UInt32(heads), UInt32(headDim), UInt32(splits)
            ].enumerated() {
                combiner.setBuffer(try buffer(device, [value]), offset: 0, index: 2 + index)
            }
            combiner.dispatchThreadgroups(
                MTLSize(width: heads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            combiner.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            return read(output, heads * headDim)
        }

        func disagreement(_ left: [Float], _ right: [Float]) -> (abs: Float, relative: Float) {
            var worstAbs: Float = 0
            var scale: Float = 0
            for index in 0..<left.count {
                worstAbs = max(worstAbs, abs(left[index] - right[index]))
                scale = max(scale, abs(left[index]))
            }
            return (worstAbs, scale > 0 ? worstAbs / scale : worstAbs)
        }

        // A short single-split arm, a mid arm where the fold's four-row unroll
        // leaves a tail, and a WINDOW arm: rows past the bias extent, so the
        // rows outside it take the zero-bias path.
        for (rows, splits) in [(200, 1), (201, 4), (1_024, 16)] {
            let keys = try buffer(device, values(rows * kvWidth, seed: 55 + rows))
            let vals = try buffer(device, values(rows * kvWidth, seed: 56 + rows))
            let perHead = try attention(
                rows: rows, splits: splits, keys: keys, vals: vals,
                ringSlot: 0, ringSlots: 0, grouped: false)
            let grouped = try attention(
                rows: rows, splits: splits, keys: keys, vals: vals,
                ringSlot: 0, ringSlots: 0, grouped: true)
            for value in grouped {
                XCTAssertTrue(value.isFinite, "\(rows) rows: grouped output must be finite")
            }
            let delta = disagreement(perHead, grouped)
            print(
                String(
                    format: "inkling2 grouped attention parity: %5d rows  splits %2d  "
                        + "|diff| %.2e rel %.2e",
                    rows, splits, delta.abs, delta.relative
                )
            )
            XCTAssertEqual(
                delta.abs, 0,
                "\(rows) rows, \(splits) splits: the grouped fold must be the per-head fold "
                    + "(worst \(delta.abs) absolute, \(delta.relative) relative)"
            )
        }

        // The ring arm: both kernels must map `(ringSlot + row) % ringSlots` the
        // same way, including the wrap. The fixture is written in RING order, so
        // a kernel that read the buffer chronologically would disagree with both
        // -- the point is only that the two agree.
        let ringRows = 40, ringSlots = 64, ringSlot = 13
        let ringKeys = try buffer(device, values(ringSlots * kvWidth, seed: 71))
        let ringVals = try buffer(device, values(ringSlots * kvWidth, seed: 72))
        let perHeadRing = try attention(
            rows: ringRows, splits: 2, keys: ringKeys, vals: ringVals,
            ringSlot: UInt32(ringSlot), ringSlots: UInt32(ringSlots), grouped: false)
        let groupedRing = try attention(
            rows: ringRows, splits: 2, keys: ringKeys, vals: ringVals,
            ringSlot: UInt32(ringSlot), ringSlots: UInt32(ringSlots), grouped: true)
        let ringDelta = disagreement(perHeadRing, groupedRing)
        print(
            String(
                format: "inkling2 grouped attention parity: %5d rows ring %2d/%2d  "
                    + "|diff| %.2e rel %.2e",
                ringRows, ringSlot, ringSlots, ringDelta.abs, ringDelta.relative
            )
        )
        XCTAssertEqual(ringDelta.abs, 0, "the wrapped ring read must match (\(ringDelta.abs))")
    }

    /// What sharing a KV head's rows across its query group is worth, priced at
    /// the published geometry.
    ///
    /// The per-head kernel's KV traffic is three times the resident rows: 24
    /// heads x `rows` x 128 wide x 4 B, keys and values separately. The grouped
    /// kernel's is 8 x the same, i.e. a third. Whether that reaches the clock is
    /// NOT obvious, and that is why this case exists rather than an argument: the
    /// three re-reads may already be served from L1/L2, in which case the win is
    /// nothing and the grouping's lower threadgroup count could even lose. So the
    /// table carries BOTH split counts -- the app's own plan, where the grouped
    /// arm runs a third of the threadgroups, and a widened one that restores the
    /// per-head arm's threadgroup count so the byte count is the only variable.
    ///
    /// Two instrument rules, both learned here. Every arm's buffers are allocated
    /// ONCE, because a fresh `makeBuffer` per round is fresh pages the GPU
    /// faults in and that alone read 3x slow. And the arms rotate by round with
    /// twenty rounds and round one discarded, because one dispatch is 0.1-0.9 ms
    /// and the GPU ramps its clock over the first few milliseconds of a process.
    ///
    /// Parity is asserted (the two kernels must agree); timing is printed and
    /// never asserted.
    func testWhatSharingAQueryGroupsKVReadSaves() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_attention_gqa"),
            "opt-in: touch /tmp/dynamoe_inkling2_attention_gqa (the GQA fan-out table)"
        )
        let (device, library, queue) = try environment()
        let heads = 24, kvHeads = 8, headDim = 128
        let groups = heads / kvHeads
        let kvWidth = kvHeads * headDim
        let dRel = 16, extent = 1_024
        let splitPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_f32"))))
        let groupPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_group_f32"))))
        let combinePipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_combine_f32"))))
        let query = try buffer(device, values(heads * headDim, seed: 81))
        let relative = try buffer(device, values(heads * dRel, seed: 82))
        let bank = try buffer(device, values(dRel * extent, seed: 83))
        let sink = try buffer(device, values(heads, seed: 84))
        let dumps = try flag(device, false)
        let zero = try buffer(device, [UInt32(0)])

        print(
            "inkling2 gqa fan-out: \(device.name), \(heads) query heads over \(kvHeads) KV heads "
                + "(\(groups) each), headDim \(headDim), window \(extent)"
        )

        func gpuMilliseconds(_ commandBuffer: MTLCommandBuffer, cpu: Double) -> Double {
            let device = commandBuffer.gpuEndTime - commandBuffer.gpuStartTime
            return device > 0 ? device * 1_000 : cpu
        }

        /// One arm, with every buffer it binds allocated up front. `run` returns
        /// the dispatch's device time.
        final class Arm {
            let label: String
            let grouped: Bool
            let splits: Int
            let threadgroups: Int
            var best = Double.greatestFiniteMagnitude
            var worst = 0.0
            private let execute: () throws -> Double
            private let readOutput: () -> [Float]
            init(
                label: String, grouped: Bool, splits: Int, threadgroups: Int,
                execute: @escaping () throws -> Double,
                readOutput: @escaping () -> [Float]
            ) {
                self.label = label
                self.grouped = grouped
                self.splits = splits
                self.threadgroups = threadgroups
                self.execute = execute
                self.readOutput = readOutput
            }
            func run() throws -> Double { try execute() }
            func output() -> [Float] { readOutput() }
        }

        func makeArm(
            label: String, grouped: Bool, splits: Int, rows: Int,
            keys: MTLBuffer, vals: MTLBuffer
        ) throws -> Arm {
            let chunk = (rows + splits - 1) / splits
            XCTAssertLessThan((splits - 1) * chunk, rows, "every split must own a row")
            let output = try buffer(device, [Float](repeating: 0, count: heads * headDim))
            let partials = try buffer(
                device, [Float](repeating: 0, count: splits * heads * (headDim + 2)))
            let scoreDump = try buffer(device, [Float](repeating: 0, count: rows))
            let core = try [
                UInt32(heads), UInt32(groups), UInt32(headDim), UInt32(kvWidth),
                UInt32(rows), UInt32(0), UInt32(rows - 1), UInt32(dRel),
                UInt32(extent), UInt32(chunk), UInt32(splits)
            ].map { try buffer(device, [$0]) }
            let kvHeadsBuffer = try buffer(device, [UInt32(kvHeads)])
            let combine = try [
                UInt32(heads), UInt32(headDim), UInt32(splits)
            ].map { try buffer(device, [$0]) }
            let pipeline = grouped ? groupPipeline : splitPipeline
            let grid = (grouped ? kvHeads : heads) * splits
            let memory = (32 + (grouped ? 3 * chunk : chunk)) * MemoryLayout<Float>.stride
            let execute: () throws -> Double = {
                let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                encoder.setComputePipelineState(pipeline)
                encoder.setBuffer(query, offset: 0, index: 0)
                encoder.setBuffer(keys, offset: 0, index: 1)
                encoder.setBuffer(vals, offset: 0, index: 2)
                encoder.setBuffer(relative, offset: 0, index: 3)
                encoder.setBuffer(bank, offset: 0, index: 4)
                encoder.setBuffer(sink, offset: 0, index: 5)
                encoder.setBuffer(partials, offset: 0, index: 6)
                for (index, constant) in core.enumerated() {
                    encoder.setBuffer(constant, offset: 0, index: 7 + index)
                }
                if grouped {
                    encoder.setBuffer(kvHeadsBuffer, offset: 0, index: 18)
                    encoder.setBuffer(scoreDump, offset: 0, index: 19)
                    encoder.setBuffer(dumps, offset: 0, index: 20)
                    encoder.setBuffer(zero, offset: 0, index: 21)
                    encoder.setBuffer(zero, offset: 0, index: 22)
                } else {
                    encoder.setBuffer(scoreDump, offset: 0, index: 18)
                    encoder.setBuffer(dumps, offset: 0, index: 19)
                    encoder.setBuffer(zero, offset: 0, index: 20)
                    encoder.setBuffer(zero, offset: 0, index: 21)
                }
                encoder.setThreadgroupMemoryLength(memory, index: 0)
                encoder.dispatchThreadgroups(
                    MTLSize(width: grid, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                encoder.endEncoding()
                let combiner = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                combiner.setComputePipelineState(combinePipeline)
                combiner.setBuffer(partials, offset: 0, index: 0)
                combiner.setBuffer(output, offset: 0, index: 1)
                for (index, constant) in combine.enumerated() {
                    combiner.setBuffer(constant, offset: 0, index: 2 + index)
                }
                combiner.dispatchThreadgroups(
                    MTLSize(width: heads, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                combiner.endEncoding()
                let began = DispatchTime.now().uptimeNanoseconds
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                if let error = commandBuffer.error { throw error }
                let cpu = Double(DispatchTime.now().uptimeNanoseconds - began) / 1_000_000
                return gpuMilliseconds(commandBuffer, cpu: cpu)
            }
            return Arm(
                label: label, grouped: grouped, splits: splits, threadgroups: grid,
                execute: execute, readOutput: { self.read(output, heads * headDim) })
        }

        func disagreement(_ left: [Float], _ right: [Float]) -> Float {
            var worst: Float = 0
            var scale: Float = 0
            for index in 0..<left.count {
                worst = max(worst, abs(left[index] - right[index]))
                scale = max(scale, abs(left[index]))
            }
            return scale > 0 ? worst / scale : worst
        }

        // The window (every sliding visit, and every full visit until the context
        // passes it) and the log-scale floor, which is what a long context's four
        // full visits cost.
        for rows in [1_024, 8_192] {
            let plan = Inkling2AttentionSplit.plan(rowCount: rows)
            // The widened count restores the per-head arm's threadgroup count, so
            // the grouped arm is not simply running a third of the machine.
            var widened = min(Inkling2AttentionSplit.maximumSplits, plan.splits * 3)
            // `chunk` is the ceiling of rows over splits, so a hand-picked count
            // can leave the last split owning no row and publishing nothing.
            while widened > 1 && (widened - 1) * ((rows + widened - 1) / widened) >= rows {
                widened -= 1
            }
            let keys = try buffer(device, values(rows * kvWidth, seed: 31 + rows))
            let vals = try buffer(device, values(rows * kvWidth, seed: 41 + rows))
            let arms = [
                try makeArm(label: "per-head, plan", grouped: false, splits: plan.splits,
                            rows: rows, keys: keys, vals: vals),
                try makeArm(label: "grouped,  plan", grouped: true, splits: plan.splits,
                            rows: rows, keys: keys, vals: vals),
                try makeArm(label: "per-head, wide", grouped: false, splits: widened,
                            rows: rows, keys: keys, vals: vals),
                try makeArm(label: "grouped,  wide", grouped: true, splits: widened,
                            rows: rows, keys: keys, vals: vals)
            ]
            // A discarded warm-up: one dispatch is well under a millisecond, so
            // a table taken from idle measures the clock ramp as much as the
            // kernel.
            for _ in 0..<40 { _ = try arms[0].run() }
            let rounds = 20
            var trace: [Double] = []
            for round in 0..<rounds {
                for offset in 0..<arms.count {
                    let arm = arms[(round + offset) % arms.count]
                    let millis = try arm.run()
                    if round > 0 {
                        arm.best = min(arm.best, millis)
                        arm.worst = max(arm.worst, millis)
                        if arm === arms[0] { trace.append(millis) }
                    }
                }
            }
            print(
                "inkling2 gqa fan-out:   per-head plan by round: "
                    + trace.map { String(format: "%.3f", $0) }.joined(separator: " ")
            )
            // A drift control: the first arm again, at the end, on its own buffers.
            var control = Double.greatestFiniteMagnitude
            for _ in 0..<4 { control = min(control, try arms[0].run()) }

            let baseline = arms[0].best
            let bytes = Double(rows * kvHeads * headDim * 2 * 4) / 1e6
            print(
                String(
                    format: "inkling2 gqa fan-out: %5d rows  %d threadgroups per-head / %d grouped "
                        + "at plan splits %d (%.1f MB of KV resident)",
                    rows, heads * plan.splits, kvHeads * plan.splits, plan.splits, bytes
                )
            )
            for (index, arm) in arms.enumerated() {
                let delta = index == 0 ? 0 : disagreement(arms[0].output(), arm.output())
                // What the grouping asks the machine to read: the resident rows
                // once for a grouped arm, once per query head otherwise.
                let traffic = bytes * (arm.grouped ? 1 : Double(groups))
                print(
                    String(
                        format: "inkling2 gqa fan-out:   %@  splits %3d  %5d tg  %8.4f ms  "
                            + "(worst %8.4f)  %6.1f GB/s over %.1f MB  %5.2fx  |diff| %.2e",
                        arm.label, arm.splits, arm.threadgroups, arm.best, arm.worst,
                        traffic / arm.best, traffic, baseline / arm.best, delta
                    )
                )
            }
            print(
                String(
                    format: "inkling2 gqa fan-out:   drift control (per-head, plan) %8.4f ms "
                        + "against %8.4f -> %.3fx",
                    control, baseline, control / baseline
                )
            )
        }
    }

    /// Where `Inkling2AttentionSplit` should cut its rows, swept at every row
    /// count a visit actually reaches.
    ///
    /// The plan picks `splits = ceil(rows / 64)`, i.e. a chunk of at most 64
    /// rows, and that is one parameter for a curve with a maximum. The GQA table
    /// beside this case found it by accident: at the 1,024-row window the plan
    /// runs 384 threadgroups where 768 measured **1.5x faster**, which is what a
    /// latency-bound stage looks like when it is given too little parallelism.
    /// So this case sweeps the split count against the row count and prints the
    /// whole surface, which is what a rule has to be chosen from.
    ///
    /// Only the shipped per-head kernel is timed: the split count is independent
    /// of which kernel form runs. The instrument rules are the ones the GQA case
    /// had to learn -- every arm's buffers allocated once, a discarded warm-up,
    /// arms rotated, round one dropped -- because a fresh buffer per round reads
    /// 3x slow and an idle GPU reads 3x slow, and both look like a result.
    func testWhereTheAttentionSplitShouldCutItsRows() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_attention_gqa"),
            "opt-in: touch /tmp/dynamoe_inkling2_attention_gqa (the attention split sweep)"
        )
        let (device, library, queue) = try environment()
        let heads = 24, kvHeads = 8, headDim = 128
        let groups = heads / kvHeads
        let kvWidth = kvHeads * headDim
        let dRel = 16, extent = 1_024
        let splitPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_f32"))))
        let combinePipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_combine_f32"))))
        let query = try buffer(device, values(heads * headDim, seed: 91))
        let relative = try buffer(device, values(heads * dRel, seed: 92))
        let bank = try buffer(device, values(dRel * extent, seed: 93))
        let sink = try buffer(device, values(heads, seed: 94))
        let dumps = try flag(device, false)
        let zero = try buffer(device, [UInt32(0)])

        func gpuMilliseconds(_ commandBuffer: MTLCommandBuffer, cpu: Double) -> Double {
            let device = commandBuffer.gpuEndTime - commandBuffer.gpuStartTime
            return device > 0 ? device * 1_000 : cpu
        }

        /// One split count's buffers and dispatch. Returns nil for a split count
        /// that would leave its last split no row, which is the one way a
        /// hand-picked count can read a stale partial.
        func arm(
            rows: Int, splits: Int, keys: MTLBuffer, vals: MTLBuffer
        ) throws -> (() throws -> Double)? {
            let chunk = (rows + splits - 1) / splits
            guard (splits - 1) * chunk < rows else { return nil }
            guard chunk <= Inkling2AttentionSplit.maximumChunk else { return nil }
            let output = try buffer(device, [Float](repeating: 0, count: heads * headDim))
            let partials = try buffer(
                device, [Float](repeating: 0, count: splits * heads * (headDim + 2)))
            let scoreDump = try buffer(device, [Float](repeating: 0, count: rows))
            let core = try [
                UInt32(heads), UInt32(groups), UInt32(headDim), UInt32(kvWidth),
                UInt32(rows), UInt32(0), UInt32(rows - 1), UInt32(dRel),
                UInt32(extent), UInt32(chunk), UInt32(splits)
            ].map { try buffer(device, [$0]) }
            let combine = try [
                UInt32(heads), UInt32(headDim), UInt32(splits)
            ].map { try buffer(device, [$0]) }
            return {
                let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                encoder.setComputePipelineState(splitPipeline)
                encoder.setBuffer(query, offset: 0, index: 0)
                encoder.setBuffer(keys, offset: 0, index: 1)
                encoder.setBuffer(vals, offset: 0, index: 2)
                encoder.setBuffer(relative, offset: 0, index: 3)
                encoder.setBuffer(bank, offset: 0, index: 4)
                encoder.setBuffer(sink, offset: 0, index: 5)
                encoder.setBuffer(partials, offset: 0, index: 6)
                for (index, constant) in core.enumerated() {
                    encoder.setBuffer(constant, offset: 0, index: 7 + index)
                }
                encoder.setBuffer(scoreDump, offset: 0, index: 18)
                encoder.setBuffer(dumps, offset: 0, index: 19)
                encoder.setBuffer(zero, offset: 0, index: 20)
                encoder.setBuffer(zero, offset: 0, index: 21)
                encoder.setThreadgroupMemoryLength(
                    (32 + chunk) * MemoryLayout<Float>.stride, index: 0)
                encoder.dispatchThreadgroups(
                    MTLSize(width: heads * splits, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                encoder.endEncoding()
                let combiner = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                combiner.setComputePipelineState(combinePipeline)
                combiner.setBuffer(partials, offset: 0, index: 0)
                combiner.setBuffer(output, offset: 0, index: 1)
                for (index, constant) in combine.enumerated() {
                    combiner.setBuffer(constant, offset: 0, index: 2 + index)
                }
                combiner.dispatchThreadgroups(
                    MTLSize(width: heads, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                combiner.endEncoding()
                let began = DispatchTime.now().uptimeNanoseconds
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                if let error = commandBuffer.error { throw error }
                let cpu = Double(DispatchTime.now().uptimeNanoseconds - began) / 1_000_000
                return gpuMilliseconds(commandBuffer, cpu: cpu)
            }
        }

        let counts = [8, 16, 24, 32, 40, 48, 64, 96, 128, 192, 256]
        print("inkling2 attention split sweep: \(device.name), \(heads) heads, window \(extent)")
        for rows in [512, 1_024, 2_048, 4_096, 8_192, 16_384, 32_768] {
            let keys = try buffer(device, values(rows * kvWidth, seed: 21 + rows))
            let vals = try buffer(device, values(rows * kvWidth, seed: 22 + rows))
            var arms: [(splits: Int, chunk: Int, run: () throws -> Double)] = []
            for splits in counts {
                guard let run = try arm(rows: rows, splits: splits, keys: keys, vals: vals)
                else { continue }
                arms.append((splits, (rows + splits - 1) / splits, run))
            }
            let plan = Inkling2AttentionSplit.plan(rowCount: rows)
            // A discarded warm-up, then the rotation.
            for index in 0..<40 { _ = try arms[index % arms.count].run() }
            var best = [Double](repeating: .greatestFiniteMagnitude, count: arms.count)
            let rounds = 12
            for round in 0..<rounds {
                for offset in 0..<arms.count {
                    let index = (round + offset) % arms.count
                    let millis = try arms[index].run()
                    if round > 0 { best[index] = min(best[index], millis) }
                }
            }
            let floor = best.min() ?? .nan
            print(String(format: "inkling2 attention split sweep: %5d rows", rows))
            for (index, arm) in arms.enumerated() {
                let marker = arm.splits == plan.splits ? "  <- plan" : ""
                print(
                    String(
                        format: "inkling2 attention split sweep:     splits %3d (chunk %4d)  "
                            + "%5d tg  %8.4f ms  %5.2fx vs best  %6.2fx vs plan%@",
                        arm.splits, arm.chunk, heads * arm.splits, best[index],
                        floor / best[index],
                        (best[arms.firstIndex { $0.splits == plan.splits } ?? 0])
                            / best[index],
                        marker
                    )
                )
            }
        }
    }

    // MARK: The four-row attention pass

    /// Slice 54: the form that ships, and that it is the same arithmetic.
    ///
    /// The probe below measures the forms side by side at the published window;
    /// this is the part that has to hold on every run, with no checkpoint and no
    /// marker. Two things are checked that a plausible mistake would break:
    ///
    /// 1. every kernel name the float32 path can pick is one this graph's
    ///    registry builds -- a missing pipeline throws at RUNTIME, on the first
    ///    visit, not at load (`groupsAttentionHeads`' lesson), and
    /// 2. the four-row form is the per-head form BIT for bit, at a chunk that
    ///    fills its quad passes AND at an odd chunk whose last row has to fall
    ///    back to the single-row loop. A pair/quad kernel that dropped, doubled
    ///    or mis-slotted its last rows would still be finite and still be fast.
    func testTheFourRowAttentionPassIsTheShippedFormAndTheSameArithmetic() throws {
        let (device, library, queue) = try environment()
        let names = [
            Inkling2MetalForward.floatSplitKernelName(grouped: false, fourRow: true, laneBias: true),
            Inkling2MetalForward.floatSplitKernelName(grouped: false, fourRow: true, laneBias: false),
            Inkling2MetalForward.floatSplitKernelName(grouped: false, fourRow: false, laneBias: true),
            Inkling2MetalForward.floatSplitKernelName(grouped: true, fourRow: true, laneBias: true)
        ]
        XCTAssertEqual(names[0], "inkling_attention_split_quad_lanes_f32")
        XCTAssertEqual(names[1], "inkling_attention_split_quad_f32")
        XCTAssertEqual(names[2], "inkling_attention_split_f32")
        XCTAssertEqual(names[3], "inkling_attention_split_group_f32")
        for name in names {
            XCTAssertTrue(
                Inkling2MetalForward.kernelNames.contains(name),
                "\(name) is dispatched but absent from the pipeline registry"
            )
            XCTAssertNoThrow(
                try device.makeComputePipelineState(
                    function: XCTUnwrap(library.makeFunction(name: name))),
                "\(name) does not build"
            )
        }

        let splitPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_f32"))))
        let combinePipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_combine_f32"))))
        let quadPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_quad_f32"))))
        let heads = 3, kvHeads = 1, headDim = 8, dRel = 2, extent = 4
        let kvWidth = kvHeads * headDim
        let query = try buffer(device, values(heads * headDim, seed: 11))
        let relative = try buffer(device, values(heads * dRel, seed: 12))
        let bank = try buffer(device, values(dRel * extent, seed: 13))
        let sink = try buffer(device, values(heads, seed: 14))
        let dumps = try flag(device, false)
        let zero = try buffer(device, [UInt32(0)])

        /// One dispatch of one form. `chunk` 5 runs one four-row pass and one
        /// single row; `chunk` 8 runs two full passes and no single row.
        func run(
            input: MTLBuffer, pipeline: MTLComputePipelineState,
            rows: Int, splits: Int, chunk: Int, keys: MTLBuffer, vals: MTLBuffer
        ) throws -> [Float] {
            let output = try buffer(device, [Float](repeating: 0, count: heads * headDim))
            let partials = try buffer(
                device, [Float](repeating: 0, count: splits * heads * (headDim + 2)))
            let scoreDump = try buffer(device, [Float](repeating: 0, count: rows))
            let core = try [
                UInt32(heads), UInt32(heads / kvHeads), UInt32(headDim), UInt32(kvWidth),
                UInt32(rows), UInt32(0), UInt32(rows - 1), UInt32(dRel),
                UInt32(extent), UInt32(chunk), UInt32(splits)
            ].map { try buffer(device, [$0]) }
            let combine = try [UInt32(heads), UInt32(headDim), UInt32(splits)]
                .map { try buffer(device, [$0]) }
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(query, offset: 0, index: 0)
            encoder.setBuffer(keys, offset: 0, index: 1)
            encoder.setBuffer(vals, offset: 0, index: 2)
            encoder.setBuffer(relative, offset: 0, index: 3)
            encoder.setBuffer(bank, offset: 0, index: 4)
            encoder.setBuffer(sink, offset: 0, index: 5)
            encoder.setBuffer(partials, offset: 0, index: 6)
            for (index, constant) in core.enumerated() {
                encoder.setBuffer(constant, offset: 0, index: 7 + index)
            }
            encoder.setBuffer(scoreDump, offset: 0, index: 18)
            encoder.setBuffer(dumps, offset: 0, index: 19)
            encoder.setBuffer(zero, offset: 0, index: 20)
            encoder.setBuffer(zero, offset: 0, index: 21)
            encoder.setThreadgroupMemoryLength(
                (32 + chunk) * MemoryLayout<Float>.stride, index: 0)
            encoder.dispatchThreadgroups(
                MTLSize(width: heads * splits, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            encoder.endEncoding()
            let combiner = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            combiner.setComputePipelineState(combinePipeline)
            combiner.setBuffer(partials, offset: 0, index: 0)
            combiner.setBuffer(output, offset: 0, index: 1)
            for (index, constant) in combine.enumerated() {
                combiner.setBuffer(constant, offset: 0, index: 2 + index)
            }
            combiner.dispatchThreadgroups(
                MTLSize(width: heads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            combiner.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            let count = heads * headDim
            let pointer = output.contents().bindMemory(to: Float.self, capacity: count)
            return Array(UnsafeBufferPointer(start: pointer, count: count))
        }

        for (rows, splits, chunk) in [(13, 3, 5), (16, 2, 8), (10, 2, 5)] {
            XCTAssertLessThanOrEqual((splits - 1) * chunk, rows - 1)
            XCTAssertGreaterThanOrEqual(splits * chunk, rows)
            let keys = try buffer(device, values(rows * kvWidth, seed: 31 + rows))
            let vals = try buffer(device, values(rows * kvWidth, seed: 41 + rows))
            let reference = try run(
                input: query, pipeline: splitPipeline, rows: rows,
                splits: splits, chunk: chunk, keys: keys, vals: vals
            )
            XCTAssertTrue(reference.allSatisfy { $0.isFinite })
            let four = try run(
                input: query, pipeline: quadPipeline, rows: rows,
                splits: splits, chunk: chunk, keys: keys, vals: vals
            )
            // A NaN would slip past a `max`-built worst case, and the shape
            // that exposed the missing tail loop produced one exactly this way.
            XCTAssertTrue(
                four.allSatisfy { $0.isFinite },
                "\(rows) rows over \(splits) splits of \(chunk) is degenerate"
            )
            let worst = zip(four, reference).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
            XCTAssertEqual(
                worst, 0,
                "\(rows) rows over \(splits) splits of \(chunk) is not the per-head answer"
            )
        }
    }

    // MARK: The attention threadgroup's width

    /// Slice 54: what an attention threadgroup's WIDTH is worth at the window.
    ///
    /// Slice 52 swept the split COUNT (8...256, a shallow curve with the 32 floor
    /// at its knee), so at the published window a visit runs 24 heads x 32 splits
    /// = 768 threadgroups of 32 lanes. That fixes the threadgroup's shape as well
    /// as its count: at 32 lanes the 128-wide dot is four FMAs a lane, the value
    /// fold owns four output dimensions a lane, and the 16-term relative bias is
    /// computed identically by EVERY lane. A wider threadgroup changes all three
    /// -- fewer FMAs a lane, fewer output dimensions a lane, the same redundant
    /// bias spread over more lanes -- and pays a two-tier reduction across warps
    /// instead of one `simd_sum`.
    ///
    /// The width is a DISPATCH parameter, not a kernel change: the kernel reads
    /// `tgSize` from `threads_per_threadgroup` and its reduction helper is
    /// already sized for any number of warps, so the first four arms cost no
    /// kernel at all. What the table then recommends -- four rows in flight --
    /// is `inkling_attention_split_quad_f32`, which is what a float32 visit
    /// DISPATCHES; the per-head kernel it is measured against stays here so the
    /// comparison can be re-run on another machine.
    ///
    /// Three things beside the sweep, because a width that wins or loses needs a
    /// mechanism:
    ///
    /// 1. a KV-LOCALITY arm -- the same work with `groups = heads`, so every
    ///    query head reads KV head 0's rows (1 MB distinct instead of 8.4). Flat
    ///    against production means the kernel is bound on its own instructions
    ///    rather than on row traffic, which is what decides whether a width is
    ///    the right lever at all;
    /// 2. the 4-row context, the row count the journal's per-visit cut is taken
    ///    at, so the two contexts can be compared on one table;
    /// 3. the width arms' answers against the shipped one, at the 1e-5 relative
    ///    bar the split form is already held to -- a wider threadgroup changes
    ///    the dot's association, so the bar cannot be bit equality, and a width
    ///    is only a candidate if it lands inside it.
    ///
    /// The KV-locality arm is timed and NOT compared: it computes a different
    /// answer on purpose.
    ///
    /// The instrument rules are slice 52's and 53's -- every arm's buffers
    /// allocated once (a fresh allocation is fresh pages, 3x), a discarded
    /// warm-up, arms rotated every round, and per-round differences summarised
    /// by median rather than the arms themselves.
    ///
    /// Opt-in: `touch /tmp/dynamoe_inkling2_attention_shape`.
    func testWhatAnAttentionThreadgroupsWidthIsWorthAtTheWindow() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_attention_shape"),
            "opt-in: touch /tmp/dynamoe_inkling2_attention_shape (the attention width sweep)"
        )
        let (device, library, queue) = try environment()
        let heads = 24, kvHeads = 8, headDim = 128
        let groups = heads / kvHeads
        let kvWidth = kvHeads * headDim
        let dRel = 16, extent = 1_024
        let splitPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_f32"))))
        let combinePipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_combine_f32"))))
        let leanPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_lean_f32"))))
        let pairPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_pair_f32"))))
        let quadPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_quad_f32"))))
        // Scaled by 1/3 so the dot's and the fold's associations are NOT exact:
        // the helper's own fixture is a multiple of 1/16, and on it every width
        // returned the shipped answer to the bit, which would let a
        // re-association pass a bit-equality assertion.
        func inexact(_ count: Int, seed: Int) -> [Float] { values(count, seed: seed).map { $0 / 3 } }
        let query = try buffer(device, inexact(heads * headDim, seed: 91))
        let relative = try buffer(device, inexact(heads * dRel, seed: 92))
        let bank = try buffer(device, inexact(dRel * extent, seed: 93))
        let sink = try buffer(device, inexact(heads, seed: 94))
        let dumps = try flag(device, false)
        let zero = try buffer(device, [UInt32(0)])

        /// One dispatch shape. `compares` marks the arms whose answer is the
        /// production one; the locality control is timed only.
        /// `form` names the kernel: the shipped one, the barrier-free twin, or
        /// the twin with two independent rows in flight.
        struct Arm {
            let label: String
            let width: Int
            let groups: Int
            let form: String
            let compares: Bool
            var splitCount: Int? = nil
        }
        var planArms: [Arm] = []
        for width in [32, 64, 128, 256] {
            planArms.append(
                Arm(label: "w\(width)", width: width, groups: groups,
                    form: "split", compares: true))
        }
        for width in [32, 128] {
            // `head / groups` is the KV head, so `groups = heads` sends every
            // query head to KV head 0: identical work, one key/value row set.
            planArms.append(
                Arm(label: "w\(width)/kv1", width: width, groups: heads,
                    form: "split", compares: false))
        }
        // The barrier-free twin, and the twin with two rows in flight. Both keep
        // the shipped arithmetic, so at the shipping width both must be the bit.
        for width in [32, 64] {
            planArms.append(
                Arm(label: "w\(width)/lean", width: width, groups: groups,
                    form: "lean", compares: true))
        }
        for width in [32, 64] {
            planArms.append(
                Arm(label: "w\(width)/pair", width: width, groups: groups,
                    form: "pair", compares: true))
        }
        for width in [32, 64] {
            planArms.append(
                Arm(label: "w\(width)/quad", width: width, groups: groups,
                    form: "quad", compares: true))
        }

        func median(_ samples: [Double]) -> Double {
            let sorted = samples.sorted()
            guard !sorted.isEmpty else { return 0 }
            return sorted.count % 2 == 1
                ? sorted[sorted.count / 2]
                : (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) / 2
        }

        let rounds = 12
        print("inkling2 attention shape: \(device.name), \(heads) heads over \(kvHeads) KV heads")
        for rowCount in [4, 1_024] {
            let plan = Inkling2AttentionSplit.plan(rowCount: rowCount)
            var arms = planArms
            if rowCount >= 512 {
                // The split count and the rows in flight interact: the sweep
                // that chose 32 ran a kernel with ONE row in flight, so the
                // optimum is re-asked on the form that ships.
                for splits in [16, 64, 128] {
                    arms.append(
                        Arm(label: "quad/\(splits)sp", width: 32, groups: groups,
                            form: "quad", compares: true, splitCount: splits))
                }
            }
            let keys = try buffer(device, values(rowCount * kvWidth, seed: 21 + rowCount))
            let vals = try buffer(device, values(rowCount * kvWidth, seed: 22 + rowCount))
            var runs: [() throws -> Double] = []
            var outputs: [MTLBuffer] = []
            for arm in arms {
                let splits = arm.splitCount ?? plan.splits
                let armChunk = (rowCount + splits - 1) / splits
                XCTAssertLessThanOrEqual((splits - 1) * armChunk, rowCount - 1,
                                         "\(arm.label) would leave its last split no row")
                let output = try buffer(device, [Float](repeating: 0, count: heads * headDim))
                let partials = try buffer(
                    device, [Float](repeating: 0,
                                    count: splits * heads * (headDim + 2)))
                let scoreDump = try buffer(device, [Float](repeating: 0, count: rowCount))
                let core = try [
                    UInt32(heads), UInt32(arm.groups), UInt32(headDim), UInt32(kvWidth),
                    UInt32(rowCount), UInt32(0), UInt32(rowCount - 1), UInt32(dRel),
                    UInt32(extent), UInt32(armChunk), UInt32(splits)
                ].map { try buffer(device, [$0]) }
                let combine = try [
                    UInt32(heads), UInt32(headDim), UInt32(splits)
                ].map { try buffer(device, [$0]) }
                let width = arm.width
                let pipeline: MTLComputePipelineState
                switch arm.form {
                case "lean": pipeline = leanPipeline
                case "pair": pipeline = pairPipeline
                case "quad": pipeline = quadPipeline
                default: pipeline = splitPipeline
                }
                runs.append {
                    let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
                    let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                    encoder.setComputePipelineState(pipeline)
                    encoder.setBuffer(query, offset: 0, index: 0)
                    encoder.setBuffer(keys, offset: 0, index: 1)
                    encoder.setBuffer(vals, offset: 0, index: 2)
                    encoder.setBuffer(relative, offset: 0, index: 3)
                    encoder.setBuffer(bank, offset: 0, index: 4)
                    encoder.setBuffer(sink, offset: 0, index: 5)
                    encoder.setBuffer(partials, offset: 0, index: 6)
                    for (index, constant) in core.enumerated() {
                        encoder.setBuffer(constant, offset: 0, index: 7 + index)
                    }
                    encoder.setBuffer(scoreDump, offset: 0, index: 18)
                    encoder.setBuffer(dumps, offset: 0, index: 19)
                    encoder.setBuffer(zero, offset: 0, index: 20)
                    encoder.setBuffer(zero, offset: 0, index: 21)
                    // The staging is the 32 reduction slots plus this arm's own
                    // chunk: a width of 256 stages eight warps, which still fits
                    // the 32 slots every arm reserves.
                    encoder.setThreadgroupMemoryLength(
                        (32 + armChunk) * MemoryLayout<Float>.stride, index: 0)
                    encoder.dispatchThreadgroups(
                        MTLSize(width: heads * splits, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
                    encoder.endEncoding()
                    let combiner = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                    combiner.setComputePipelineState(combinePipeline)
                    combiner.setBuffer(partials, offset: 0, index: 0)
                    combiner.setBuffer(output, offset: 0, index: 1)
                    for (index, constant) in combine.enumerated() {
                        combiner.setBuffer(constant, offset: 0, index: 2 + index)
                    }
                    combiner.dispatchThreadgroups(
                        MTLSize(width: heads, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    combiner.endEncoding()
                    let began = DispatchTime.now().uptimeNanoseconds
                    commandBuffer.commit()
                    commandBuffer.waitUntilCompleted()
                    if let error = commandBuffer.error { throw error }
                    let cpu = Double(DispatchTime.now().uptimeNanoseconds - began) / 1_000_000
                    let gpu = (commandBuffer.gpuEndTime - commandBuffer.gpuStartTime) * 1_000
                    return gpu > 0 ? gpu : cpu
                }
                outputs.append(output)
            }
            // A discarded warm-up, rotating, so the GPU's clock ramp is not the
            // first arm's advantage.
            for index in 0..<40 { _ = try runs[index % runs.count]() }
            var samples = [[Double]](repeating: [], count: runs.count)
            for round in 0..<rounds {
                for offset in 0..<runs.count {
                    let index = (round + offset) % runs.count
                    samples[index].append(try runs[index]())
                }
            }

            // The requested bytes the per-head form asks for: every query head
            // reads its own KV head's key and value rows, so the three heads a
            // KV head serves each read them.
            let requested = Double(heads * rowCount * headDim * 4 * 2) / 1_000_000
            let distinct = Double(kvHeads * rowCount * headDim * 4 * 2) / 1_000_000
            print(
                String(
                    format: "inkling2 attention shape: %5d rows, plan %d splits (chunk %d), "
                        + "%d threadgroups, requests %.2f MB / touches %.2f MB",
                    rowCount, plan.splits, plan.chunk, heads * plan.splits, requested, distinct
                )
            )
            let base = median(samples[0])
            for (index, arm) in arms.enumerated() {
                let mine = samples[index]
                let deltas = zip(samples[0], mine).map { $0 - $1 }
                let paired = median(deltas)
                let trace = mine.map { String(format: "%.3f", $0) }.joined(separator: " ")
                print(
                    String(
                        format: "inkling2 attention shape:   %-9@ %8.4f ms  %5.2fx vs per-head "
                            + "paired %+7.4f ms  %6.1f GB/s  %@%@",
                        arm.label as NSString, median(mine), base / max(median(mine), 1e-9),
                        paired,
                        arm.compares
                            ? requested / max(median(mine), 1e-9)
                            : distinct / max(median(mine), 1e-9),
                        arm.compares ? "" : "(distinct) ",
                        trace as NSString
                    )
                )
            }

            // A wider threadgroup re-associates the dot, so the answer is held
            // to the split form's own bar rather than to the bit.
            func hostOutput(_ raw: MTLBuffer) -> [Float] {
                let count = heads * headDim
                let pointer = raw.contents().bindMemory(to: Float.self, capacity: count)
                return Array(UnsafeBufferPointer(start: pointer, count: count))
            }
            let reference = hostOutput(outputs[0])
            XCTAssertTrue(reference.allSatisfy { $0.isFinite })
            let scale = reference.reduce(Float(0)) { max($0, abs($1)) }
            for (index, arm) in arms.enumerated() where arm.compares && index > 0 {
                let mine = hostOutput(outputs[index])
                XCTAssertEqual(mine.count, reference.count)
                let worst = zip(mine, reference).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
                let difference = worst / max(scale, 1e-9)
                print(
                    String(
                        format: "inkling2 attention shape:   %@ leaves the per-head answer by "
                            + "%.2e relative",
                        arm.label, difference
                    )
                )
                // The lean twin keeps the shipped arithmetic and only drops
                // barriers and redundant exponentials, so at the shipping
                // width it must be the BIT; anything wider re-associates the
                // dot and is held to the split form's own bar instead.
                // Bit equality holds for a kernel that keeps the shipped
                // arithmetic AT THE PLAN'S OWN SPLIT COUNT. A different split
                // count re-associates the softmax across splits, exactly as the
                // split form already does against the single-threadgroup kernel.
                let keepsTheArithmetic =
                    arm.form != "split" && arm.width == 32 && arm.splitCount == nil
                XCTAssertLessThanOrEqual(
                    difference, keepsTheArithmetic ? 0 : 1e-5,
                    "\(arm.label) is not the shipped answer"
                )
            }
        }
    }

    // MARK: The relative bias's dependent chain

    /// Slice 60: the lane-distributed bias is the same dot product summed in a
    /// tree rather than left to right.
    ///
    /// Slice 54 left the `dRel`-term chain as a row's longest serial piece and
    /// said a re-associated form would need its own arm rather than a
    /// bit-equality assertion, because it is NOT the sequential form's bits.
    /// This pins the three things that would turn a wrong answer plausible
    /// rather than loud:
    ///
    ///  * a full quad pass and its partial tail agree with the sequential form
    ///    inside the split form's own 1e-5 bar, at the shipped 32 lanes;
    ///  * a `dRel` wider than a warp walks the `r += 32` loop and still agrees;
    ///  * a threadgroup wider than a warp takes the sequential fallback, and
    ///    there the two kernels must be the BIT -- the fallback is the same
    ///    arithmetic, so anything else is the lane path leaking into it (or a
    ///    reduction that is not the warp the helper assumes).
    ///
    /// Finiteness is asserted first: a NaN slips past a `max`-built worst case,
    /// which slice 54 learned from the missing quad tail.
    func testTheLaneDistributedBiasKeepsTheSequentialChainsAnswer() throws {
        let (device, library, queue) = try environment()
        let quadPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_quad_f32"))))
        let lanesPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_quad_lanes_f32"))))
        let combinePipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_combine_f32"))))
        let dumps = try flag(device, false)
        let zero = try buffer(device, [UInt32(0)])

        /// `values()` is a multiple of 1/16, so a re-association of an exact
        /// sum would pass a comparison it cannot fail. A third keeps the
        /// products inexact, which is the difference between this and slice
        /// 54's first, useless bit-equality sweep.
        func inexact(_ count: Int, seed: Int) -> [Float] {
            values(count, seed: seed).map { $0 / 3 }
        }

        /// One dispatch of one form, reduced to the same per-head output.
        func attend(
            heads: Int, kvHeads: Int, headDim: Int, dRel: Int, extent: Int,
            rows: Int, splits: Int, chunk: Int, width: Int,
            pipeline: MTLComputePipelineState,
            query: MTLBuffer, keys: MTLBuffer, vals: MTLBuffer,
            relative: MTLBuffer, bank: MTLBuffer, sink: MTLBuffer
        ) throws -> [Float] {
            let kvWidth = kvHeads * headDim
            let output = try buffer(device, [Float](repeating: 0, count: heads * headDim))
            let partials = try buffer(
                device, [Float](repeating: 0, count: splits * heads * (headDim + 2)))
            let scoreDump = try buffer(device, [Float](repeating: 0, count: rows))
            let core = try [
                UInt32(heads), UInt32(heads / kvHeads), UInt32(headDim), UInt32(kvWidth),
                UInt32(rows), UInt32(0), UInt32(rows - 1), UInt32(dRel),
                UInt32(extent), UInt32(chunk), UInt32(splits)
            ].map { try buffer(device, [$0]) }
            let combine = try [UInt32(heads), UInt32(headDim), UInt32(splits)]
                .map { try buffer(device, [$0]) }
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(query, offset: 0, index: 0)
            encoder.setBuffer(keys, offset: 0, index: 1)
            encoder.setBuffer(vals, offset: 0, index: 2)
            encoder.setBuffer(relative, offset: 0, index: 3)
            encoder.setBuffer(bank, offset: 0, index: 4)
            encoder.setBuffer(sink, offset: 0, index: 5)
            encoder.setBuffer(partials, offset: 0, index: 6)
            for (index, constant) in core.enumerated() {
                encoder.setBuffer(constant, offset: 0, index: 7 + index)
            }
            encoder.setBuffer(scoreDump, offset: 0, index: 18)
            encoder.setBuffer(dumps, offset: 0, index: 19)
            encoder.setBuffer(zero, offset: 0, index: 20)
            encoder.setBuffer(zero, offset: 0, index: 21)
            encoder.setThreadgroupMemoryLength(
                (32 + chunk) * MemoryLayout<Float>.stride, index: 0)
            encoder.dispatchThreadgroups(
                MTLSize(width: heads * splits, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
            encoder.endEncoding()
            let combiner = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            combiner.setComputePipelineState(combinePipeline)
            combiner.setBuffer(partials, offset: 0, index: 0)
            combiner.setBuffer(output, offset: 0, index: 1)
            for (index, constant) in combine.enumerated() {
                combiner.setBuffer(constant, offset: 0, index: 2 + index)
            }
            combiner.dispatchThreadgroups(
                MTLSize(width: heads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            combiner.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            let count = heads * headDim
            let pointer = output.contents().bindMemory(to: Float.self, capacity: count)
            return Array(UnsafeBufferPointer(start: pointer, count: count))
        }

        func check(
            label: String, heads: Int, kvHeads: Int, headDim: Int, dRel: Int, extent: Int,
            rows: Int, splits: Int, chunk: Int, width: Int, bit: Bool
        ) throws {
            let kvWidth = kvHeads * headDim
            let query = try buffer(device, inexact(heads * headDim, seed: 71))
            let relative = try buffer(device, inexact(heads * dRel, seed: 72))
            let bank = try buffer(device, inexact(dRel * extent, seed: 73))
            let sink = try buffer(device, inexact(heads, seed: 74))
            let keys = try buffer(device, inexact(rows * kvWidth, seed: 75))
            let vals = try buffer(device, inexact(rows * kvWidth, seed: 76))
            let reference = try attend(
                heads: heads, kvHeads: kvHeads, headDim: headDim, dRel: dRel,
                extent: extent, rows: rows, splits: splits, chunk: chunk, width: width,
                pipeline: quadPipeline, query: query, keys: keys, vals: vals,
                relative: relative, bank: bank, sink: sink
            )
            XCTAssertTrue(
                reference.allSatisfy { $0.isFinite },
                "\(label): the sequential form is not finite")
            let mine = try attend(
                heads: heads, kvHeads: kvHeads, headDim: headDim, dRel: dRel,
                extent: extent, rows: rows, splits: splits, chunk: chunk, width: width,
                pipeline: lanesPipeline, query: query, keys: keys, vals: vals,
                relative: relative, bank: bank, sink: sink
            )
            XCTAssertTrue(
                mine.allSatisfy { $0.isFinite },
                "\(label): the lane form is not finite")
            let scale = reference.reduce(Float(0)) { Swift.max($0, abs($1)) }
            let worst = zip(mine, reference).reduce(Float(0)) { Swift.max($0, abs($1.0 - $1.1)) }
            if bit {
                XCTAssertEqual(
                    worst, 0,
                    "\(label): a wider threadgroup must take the sequential fallback bit for bit")
            } else {
                XCTAssertLessThanOrEqual(
                    worst / Swift.max(scale, 1e-9), 1e-5,
                    "\(label): the lane form left the sequential answer")
            }
        }

        // One shape with a full quad pass and a partial tail, two more with a
        // different pass/tail split, then the two cases the shipped geometry
        // never takes.
        for (rows, splits, chunk) in [(13, 3, 5), (16, 2, 8), (10, 2, 5)] {
            XCTAssertLessThanOrEqual((splits - 1) * chunk, rows - 1)
            XCTAssertGreaterThanOrEqual(splits * chunk, rows)
            try check(
                label: "\(rows) rows over \(splits) splits of \(chunk)",
                heads: 3, kvHeads: 1, headDim: 8, dRel: 2, extent: 4,
                rows: rows, splits: splits, chunk: chunk, width: 32, bit: false)
        }
        try check(
            label: "a dRel wider than a warp", heads: 2, kvHeads: 1, headDim: 4,
            dRel: 40, extent: 6, rows: 7, splits: 2, chunk: 4, width: 32, bit: false)
        try check(
            label: "a 64-lane threadgroup", heads: 3, kvHeads: 1, headDim: 8,
            dRel: 2, extent: 4, rows: 13, splits: 3, chunk: 5, width: 64, bit: true)
    }

    // MARK: What the bias chain is worth

    /// Slice 60: what the lane-distributed relative bias is worth to the kernel
    /// at the published geometry.
    ///
    /// The shipped quad kernel gives every one of its 32 lanes the same 16-term
    /// chain, four chains a pass, so a lane issues 64 dependent FMAs and 64 bank
    /// loads for four values a warp only needs once. `..._quad_lanes_f32` gives
    /// lane `l` term `l` and folds the warp with one `simd_sum` a row. This
    /// prices the two forms on identical buffers, with the combine each needs,
    /// at the two row counts the journal reads (the 1,024-row window and the
    /// 4-row visit).
    ///
    /// Instrument rules are slices 52-54's: every buffer allocated once (fresh
    /// pages read 3x), a discarded warm-up, arms rotated every round, medians.
    ///
    /// Opt-in: `touch /tmp/dynamoe_inkling2_attention_bias_lanes`.
    func testWhatTheLaneDistributedBiasIsWorthAtTheWindow() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_attention_bias_lanes"),
            "opt-in: touch /tmp/dynamoe_inkling2_attention_bias_lanes (the bias-chain arm)"
        )
        let (device, library, queue) = try environment()
        let heads = 24, kvHeads = 8, headDim = 128
        let groups = heads / kvHeads
        let kvWidth = kvHeads * headDim
        let dRel = 16, extent = 1_024
        let quadPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_quad_f32"))))
        let lanesPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_quad_lanes_f32"))))
        let combinePipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_combine_f32"))))
        func inexact(_ count: Int, seed: Int) -> [Float] { values(count, seed: seed).map { $0 / 3 } }
        let query = try buffer(device, inexact(heads * headDim, seed: 91))
        let relative = try buffer(device, inexact(heads * dRel, seed: 92))
        let bank = try buffer(device, inexact(dRel * extent, seed: 93))
        let sink = try buffer(device, inexact(heads, seed: 94))
        let dumps = try flag(device, false)
        let zero = try buffer(device, [UInt32(0)])

        func median(_ samples: [Double]) -> Double {
            let sorted = samples.sorted()
            guard !sorted.isEmpty else { return 0 }
            return sorted.count % 2 == 1
                ? sorted[sorted.count / 2]
                : (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) / 2
        }

        let rounds = 12
        print("inkling2 bias lanes: \(device.name), \(heads) heads over \(kvHeads) KV heads")
        for rowCount in [4, 1_024] {
            let plan = Inkling2AttentionSplit.plan(rowCount: rowCount)
            let keys = try buffer(device, values(rowCount * kvWidth, seed: 21 + rowCount))
            let vals = try buffer(device, values(rowCount * kvWidth, seed: 22 + rowCount))
            let arms: [(label: String, pipeline: MTLComputePipelineState)] = [
                ("quad", quadPipeline),
                ("quad/biaslanes", lanesPipeline)
            ]
            var runs: [() throws -> Double] = []
            var outputs: [MTLBuffer] = []
            for arm in arms {
                let splits = plan.splits
                let armChunk = (rowCount + splits - 1) / splits
                let output = try buffer(device, [Float](repeating: 0, count: heads * headDim))
                let partials = try buffer(
                    device, [Float](repeating: 0,
                                    count: splits * heads * (headDim + 2)))
                let scoreDump = try buffer(device, [Float](repeating: 0, count: rowCount))
                let core = try [
                    UInt32(heads), UInt32(groups), UInt32(headDim), UInt32(kvWidth),
                    UInt32(rowCount), UInt32(0), UInt32(rowCount - 1), UInt32(dRel),
                    UInt32(extent), UInt32(armChunk), UInt32(splits)
                ].map { try buffer(device, [$0]) }
                let combine = try [
                    UInt32(heads), UInt32(headDim), UInt32(splits)
                ].map { try buffer(device, [$0]) }
                let pipeline = arm.pipeline
                runs.append {
                    let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
                    let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                    encoder.setComputePipelineState(pipeline)
                    encoder.setBuffer(query, offset: 0, index: 0)
                    encoder.setBuffer(keys, offset: 0, index: 1)
                    encoder.setBuffer(vals, offset: 0, index: 2)
                    encoder.setBuffer(relative, offset: 0, index: 3)
                    encoder.setBuffer(bank, offset: 0, index: 4)
                    encoder.setBuffer(sink, offset: 0, index: 5)
                    encoder.setBuffer(partials, offset: 0, index: 6)
                    for (index, constant) in core.enumerated() {
                        encoder.setBuffer(constant, offset: 0, index: 7 + index)
                    }
                    encoder.setBuffer(scoreDump, offset: 0, index: 18)
                    encoder.setBuffer(dumps, offset: 0, index: 19)
                    encoder.setBuffer(zero, offset: 0, index: 20)
                    encoder.setBuffer(zero, offset: 0, index: 21)
                    encoder.setThreadgroupMemoryLength(
                        (32 + armChunk) * MemoryLayout<Float>.stride, index: 0)
                    encoder.dispatchThreadgroups(
                        MTLSize(width: heads * splits, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    encoder.endEncoding()
                    let combiner = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                    combiner.setComputePipelineState(combinePipeline)
                    combiner.setBuffer(partials, offset: 0, index: 0)
                    combiner.setBuffer(output, offset: 0, index: 1)
                    for (index, constant) in combine.enumerated() {
                        combiner.setBuffer(constant, offset: 0, index: 2 + index)
                    }
                    combiner.dispatchThreadgroups(
                        MTLSize(width: heads, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    combiner.endEncoding()
                    let began = DispatchTime.now().uptimeNanoseconds
                    commandBuffer.commit()
                    commandBuffer.waitUntilCompleted()
                    if let error = commandBuffer.error { throw error }
                    let cpu = Double(DispatchTime.now().uptimeNanoseconds - began) / 1_000_000
                    let gpu = (commandBuffer.gpuEndTime - commandBuffer.gpuStartTime) * 1_000
                    return gpu > 0 ? gpu : cpu
                }
                outputs.append(output)
            }
            for index in 0..<40 { _ = try runs[index % runs.count]() }
            var samples = [[Double]](repeating: [], count: runs.count)
            for round in 0..<rounds {
                for offset in 0..<runs.count {
                    let index = (round + offset) % runs.count
                    samples[index].append(try runs[index]())
                }
            }
            print(
                String(
                    format: "inkling2 bias lanes: %5d rows, plan %d splits (chunk %d), "
                        + "%d threadgroups",
                    rowCount, plan.splits, plan.chunk, heads * plan.splits
                )
            )
            let base = median(samples[0])
            for (index, arm) in arms.enumerated() {
                let mine = samples[index]
                let deltas = zip(samples[0], mine).map { $0 - $1 }
                print(
                    String(
                        format: "inkling2 bias lanes:   %-14@ %8.4f ms  %5.2fx  "
                            + "paired %+7.4f ms",
                        arm.label as NSString, median(mine),
                        base / Swift.max(median(mine), 1e-9), median(deltas)
                    )
                )
            }
            func hostOutput(_ raw: MTLBuffer) -> [Float] {
                let count = heads * headDim
                let pointer = raw.contents().bindMemory(to: Float.self, capacity: count)
                return Array(UnsafeBufferPointer(start: pointer, count: count))
            }
            let reference = hostOutput(outputs[0])
            XCTAssertTrue(reference.allSatisfy { $0.isFinite })
            let scale = reference.reduce(Float(0)) { Swift.max($0, abs($1)) }
            let mine = hostOutput(outputs[1])
            XCTAssertTrue(mine.allSatisfy { $0.isFinite })
            let worst = zip(mine, reference).reduce(Float(0)) { Swift.max($0, abs($1.0 - $1.1)) }
            print(
                String(
                    format: "inkling2 bias lanes:   the lane form leaves the sequential answer "
                        + "by %.2e relative",
                    worst / Swift.max(scale, 1e-9)
                )
            )
            XCTAssertLessThanOrEqual(
                worst / Swift.max(scale, 1e-9), 1e-5,
                "the lane-distributed bias must stay inside the split form's own bar")
        }
    }

    /// Slice 60: what the lane-distributed bias is worth to a decoded POSITION.
    ///
    /// The isolated table prices the kernel at the window; this measures the
    /// shipped walk, where a local visit's row count grows from one to the
    /// window and the eight full visits grow with the position, on the
    /// checkpoint's own weights and through the shipped schedule. Each arm is a
    /// whole 1,032-position walk, with a discarded warm-up per arm and the arms
    /// rotated round by round, so the arm that runs first cannot own the clock.
    ///
    /// The gate is the greedy continuation, not a tolerance: the two arms are
    /// the same dot product in a different order, so every position's token must
    /// be the same, and the top-1/top-2 gap is printed beside the movement
    /// because a fixed per-logit bar cannot name the right number here -- 4e-07
    /// in one visit's attention leaves the 24-layer stack amplified by four
    /// orders of magnitude, while the decision is still the same token.
    /// `testTheLaneDistributedBiasKeepsTheSequentialChainsAnswer` pins the
    /// kernel; this asks whether the walk can see it.
    ///
    /// Opt-in: `touch /tmp/dynamoe_inkling2_attention_bias_position` (~260 s).
    func testWhatTheLaneDistributedBiasIsWorthToAPosition() throws {
        let marker = "/tmp/dynamoe_inkling2_attention_bias_position"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("opt-in: touch \(marker) (the bias-chain position A/B)")
        }
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let seed = try tokenizer.encode(
            text: "The quick brown fox jumps over the lazy dog, and the dog does not mind it at all."
        ).map { Int($0) }
        let window = config.slidingWindowSize
        XCTAssertEqual(window, 1_024)
        let positions = window + 8
        let ids = (0..<positions).map { seed[$0 % seed.count] }

        let forward = try Inkling2CPUForward(
            config: config, weights: source,
            options: Inkling2ForwardOptions(maxPositions: positions, kvStorage: .float32)
        )
        let executor = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: deviceWeights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: positions, storage: .float32
        )
        defer {
            forward.visitRunner = nil
            forward.positionRunner = nil
            forward.headRunner = nil
            executor.removeExpertArena()
            executor.lanesAttentionBias = true
        }
        _ = try inkling2InstallExpertArenas(
            executor: executor, weights: deviceWeights, summary: summary,
            snapshot: snapshot, config: config, catalog: catalog,
            positions: positions, kvElementBytes: Inkling2KVStorage.float32.bytesPerElement
        )
        executor.quantizedProjections = try Inkling2QuantizedProjections.build(
            device: device, queue: queue, library: library,
            weights: deviceWeights, config: config
        )
        forward.headRunner = { hidden in
            try executor.headLogits(hidden: hidden, workspace: workspace)
        }

        let profiledPositions = 24
        let profiledFrom = positions - profiledPositions

        struct Row {
            let token: Int
            let maximum: Float
            let runnerUp: Float
            let squares: Double
        }
        func summarize(_ row: [Float]) -> Row {
            var token = 0
            var maximum = -Float.infinity
            var runnerUp = -Float.infinity
            var squares = 0.0
            for (index, value) in row.enumerated() {
                if value > maximum {
                    runnerUp = maximum
                    maximum = value
                    token = index
                } else if value > runnerUp {
                    runnerUp = value
                }
                squares += Double(value) * Double(value)
            }
            return Row(token: token, maximum: maximum, runnerUp: runnerUp, squares: squares)
        }

        /// One walk with the bias seam at `lanes`. The schedule profile is
        /// armed over the last 24 positions.
        func walk(lanes: Bool) throws -> (ms: Double, rows: [Row], table: String, commits: Int) {
            executor.lanesAttentionBias = lanes
            forward.reset()
            forward.visitRunner = nil
            forward.positionRunner = { position, embedding in
                try executor.runPosition(
                    embedding, position: position, workspace: workspace,
                    profile: position >= profiledFrom ? executor.visitProfile : nil
                )
            }
            executor.visitProfile.reset()
            var rows: [Row] = []
            rows.reserveCapacity(positions)
            let began = DispatchTime.now().uptimeNanoseconds
            for (position, id) in ids.enumerated() {
                rows.append(
                    summarize(try forward.forwardToken(token: UInt32(id), position: position)))
            }
            let ms = Double(DispatchTime.now().uptimeNanoseconds - began) / 1e6 / Double(positions)
            let schedule = executor.visitProfile.timing(.positionSchedule)
            let count = Double(profiledPositions)
            let table = String(
                format: "schedule %.2f = encode %.2f + drain %.2f (device %.2f)",
                Double(schedule.wallNanoseconds) / count / 1_000_000,
                Double(schedule.encodeNanoseconds) / count / 1_000_000,
                Double(schedule.drainNanoseconds) / count / 1_000_000,
                Double(schedule.deviceNanoseconds) / count / 1_000_000
            )
            return (ms, rows, table, schedule.commits)
        }

        _ = try walk(lanes: true)
        _ = try walk(lanes: false)

        var pairs: [(off: Double, on: Double)] = []
        for round in 0..<3 {
            let offFirst = round % 2 == 0
            let first = try walk(lanes: offFirst)
            let second = try walk(lanes: !offFirst)
            let off = offFirst ? second : first
            let on = offFirst ? first : second
            XCTAssertEqual(off.rows.count, on.rows.count)
            var moved = 0
            var firstMoved = ""
            var notFinite = 0
            var worstMaximum = 0.0
            var worstGapDrift = 0.0
            var worstSquares = 0.0
            var smallestGap = Double.infinity
            var negativeGap = 0
            for (position, pair) in zip(off.rows, on.rows).enumerated() {
                if pair.0.token != pair.1.token {
                    moved += 1
                    if firstMoved.isEmpty {
                        firstMoved = "position \(position): \(pair.0.token) -> \(pair.1.token)"
                    }
                }
                if !pair.0.maximum.isFinite || !pair.1.maximum.isFinite {
                    notFinite += 1
                    continue
                }
                // A per-logit bar is the wrong gate here: the walk is 24 layers of
                // residual arithmetic, so a 4e-07 kernel difference reaches the
                // final logits amplified into a class a fixed tolerance cannot
                // name (measured 7.7e-02 absolute). What must hold is the
                // DECISION -- the same token on top -- and the GAP it was
                // decided by, so the movement and the margin are printed
                // together and the gap's sign is asserted on both arms.
                worstMaximum = Swift.max(
                    worstMaximum, abs(Double(pair.0.maximum) - Double(pair.1.maximum)))
                let gap = Double(pair.0.maximum - pair.0.runnerUp)
                let laneGap = Double(pair.1.maximum - pair.1.runnerUp)
                smallestGap = Swift.min(smallestGap, Swift.min(gap, laneGap))
                if laneGap <= 0 { negativeGap += 1 }
                worstGapDrift = Swift.max(worstGapDrift, abs(gap - laneGap))
                let squares = Swift.max(pair.0.squares, 1e-9)
                worstSquares = Swift.max(
                    worstSquares, abs(pair.0.squares - pair.1.squares) / squares)
            }
            pairs.append((off: off.ms, on: on.ms))
            print(String(
                format: "inkling2 bias position: round %d: sequential %.2f ms, lane bias "
                    + "%.2f ms, saving %.2f ms; tokens moved %d, worst top-1 drift "
                    + "%.2e, worst gap drift %.2e, smallest gap %.2e, worst sumsq %.2e",
                round, off.ms, on.ms, off.ms - on.ms, moved, worstMaximum,
                worstGapDrift, smallestGap, worstSquares
            ))
            if round == 0 {
                print("inkling2 bias position: sequential " + off.table)
                print("inkling2 bias position: lane bias  " + on.table)
                XCTAssertEqual(
                    off.commits, profiledPositions * config.numPasses,
                    "both arms run the shipped schedule: one segment a pass"
                )
                XCTAssertEqual(on.commits, profiledPositions * config.numPasses)
            }
            XCTAssertEqual(
                moved, 0,
                "the greedy continuation must not move: " + firstMoved
            )
            XCTAssertEqual(notFinite, 0, "every position's maximum must be finite on both arms")
            XCTAssertEqual(
                negativeGap, 0,
                "a position's lane-arm top-1 must stay ahead of its runner-up"
            )
        }
        let savings = pairs.map { $0.off - $0.on }.sorted()
        let median = savings[savings.count / 2]
        let meanOff = pairs.map { $0.off }.reduce(0, +) / Double(pairs.count)
        let meanOn = pairs.map { $0.on }.reduce(0, +) / Double(pairs.count)
        print(String(
            format: "inkling2 bias position: the position: %.2f -> %.2f ms, saving %.2f ms "
                + "(%.1f%%), paired spread %.2f...%.2f",
            meanOff, meanOn, median, 100 * median / meanOff,
            savings.first ?? 0, savings.last ?? 0
        ))
        XCTAssertGreaterThan(
            median, 0,
            "the lane-distributed bias must not cost a position: "
                + String(format: "%.2f -> %.2f ms", meanOff, meanOn)
        )
    }

    // MARK: The encode's two lookups

    /// What a packed catalog table and a resolved bank header are worth to a
    /// position, in one process, with the two seams switched independently.
    ///
    /// Slice 59's census put the encode inside a position at 1.80 ms, of which
    /// 0.26 was 2,086 string-keyed catalog lookups and 0.19 was 96 per-call bank
    /// resolves. Both are pure host work between the segments, so the position
    /// is where they have to be priced -- and a full-factorial arm split is the
    /// only way to see whether the second one still pays once the first has cut
    /// the lookup it was mostly made of.
    ///
    /// The walk is the journal's: 1,032 positions, `runPosition` for every one,
    /// the whole-set arena, the FP8 store built by the app's own entry point.
    /// One discarded warm-up fills the arena, then two rounds take the four arms
    /// in ROTATED order, because the arm that runs first in a cold process reads
    /// 20 ms/position slower for a reason that is not the arm (slice 60).
    ///
    /// The gate is the answer, not a tolerance: every arm's greedy token at
    /// every position must be the same one the baseline picks. A table that
    /// misroutes a tensor or a header that binds the previous layer's bytes does
    /// not throw -- it answers differently -- and 1,032 positions over 24
    /// residual layers is what makes a single wrong byte visible.
    ///
    /// Opt-in: `touch /tmp/dynamoe_inkling2_catalog_table`, `-O` only; about
    /// 275 s (nine walks of 1,032 positions).
    func testWhatTheCatalogTableAndTheBankHeaderAreWorthToAPosition() throws {
        let marker = "/tmp/dynamoe_inkling2_catalog_table"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("opt-in: touch \(marker) (the catalog table's position A/B)")
        }
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let seed = try tokenizer.encode(
            text: "The quick brown fox jumps over the lazy dog, and the dog does not mind it at all."
        ).map { Int($0) }
        let window = config.slidingWindowSize
        XCTAssertEqual(window, 1_024)
        let positions = window + 8
        let ids = (0..<positions).map { seed[$0 % seed.count] }

        let forward = try Inkling2CPUForward(
            config: config, weights: source,
            options: Inkling2ForwardOptions(maxPositions: positions, kvStorage: .float32)
        )
        let executor = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: deviceWeights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: positions, storage: .float32
        )
        defer {
            forward.visitRunner = nil
            forward.positionRunner = nil
            forward.headRunner = nil
            executor.removeExpertArena()
            Inkling2WeightCatalog.usesSlotTable = true
            Inkling2DeviceWeights.cachesBankHeaders = true
        }
        _ = try inkling2InstallExpertArenas(
            executor: executor, weights: deviceWeights, summary: summary,
            snapshot: snapshot, config: config, catalog: catalog,
            positions: positions, kvElementBytes: Inkling2KVStorage.float32.bytesPerElement
        )
        executor.quantizedProjections = try Inkling2QuantizedProjections.build(
            device: device, queue: queue, library: library,
            weights: deviceWeights, config: config
        )
        forward.headRunner = { hidden in
            try executor.headLogits(hidden: hidden, workspace: workspace)
        }

        let profiledPositions = 24
        let profiledFrom = positions - profiledPositions

        struct Arm {
            let name: String
            let table: Bool
            let header: Bool
        }
        let arms = [
            Arm(name: "baseline", table: false, header: false),
            Arm(name: "table", table: true, header: false),
            Arm(name: "header", table: false, header: true),
            Arm(name: "both", table: true, header: true),
        ]

        /// One walk with both seams at the arm's setting. The schedule profile
        /// is armed over the last 24 positions; the token is the greedy one.
        func walk(_ arm: Arm) throws -> (ms: Double, tokens: [Int], table: String) {
            Inkling2WeightCatalog.usesSlotTable = arm.table
            Inkling2DeviceWeights.cachesBankHeaders = arm.header
            forward.reset()
            forward.visitRunner = nil
            forward.positionRunner = { position, embedding in
                try executor.runPosition(
                    embedding, position: position, workspace: workspace,
                    profile: position >= profiledFrom ? executor.visitProfile : nil
                )
            }
            executor.visitProfile.reset()
            var tokens: [Int] = []
            tokens.reserveCapacity(positions)
            let began = DispatchTime.now().uptimeNanoseconds
            for (position, id) in ids.enumerated() {
                let logits = try forward.forwardToken(token: UInt32(id), position: position)
                var token = 0
                var best = -Float.infinity
                for (index, value) in logits.enumerated() where value > best {
                    best = value
                    token = index
                }
                tokens.append(token)
            }
            let ms = Double(DispatchTime.now().uptimeNanoseconds - began) / 1e6 / Double(positions)
            let schedule = executor.visitProfile.timing(.positionSchedule)
            let count = Double(profiledPositions)
            let table = String(
                format: "schedule %.2f = encode %.2f + drain %.2f (device %.2f)",
                Double(schedule.wallNanoseconds) / count / 1_000_000,
                Double(schedule.encodeNanoseconds) / count / 1_000_000,
                Double(schedule.drainNanoseconds) / count / 1_000_000,
                Double(schedule.deviceNanoseconds) / count / 1_000_000
            )
            return (ms, tokens, table)
        }

        _ = try walk(arms[3])
        var measured: [String: [Double]] = [:]
        var encodes: [String: [Double]] = [:]
        // The baseline's answer is taken once, in round 0, and every later arm
        // is held to it -- including round 1's arms, which run before round 1's
        // baseline.
        var baselineTokens: [Int] = []
        for round in 0..<2 {
            // Round 0 runs the arms in order, round 1 backwards: the first arm
            // of a round is the one that can pay the previous round's cold fill.
            let order = round == 0 ? Array(arms.indices) : Array(arms.indices.reversed())
            for index in order {
                let arm = arms[index]
                let result = try walk(arm)
                if arm.name == "baseline" {
                    baselineTokens = result.tokens
                } else {
                    var moved = 0
                    var firstMoved = ""
                    for (position, pair) in zip(baselineTokens, result.tokens).enumerated()
                    where pair.0 != pair.1 {
                        moved += 1
                        if firstMoved.isEmpty {
                            firstMoved = "position \(position): \(pair.0) -> \(pair.1)"
                        }
                    }
                    XCTAssertEqual(
                        moved, 0,
                        "\(arm.name) moved the greedy continuation: " + firstMoved
                    )
                }
                measured[arm.name, default: []].append(result.ms)
                // `encode` from the schedule string is parsed back out of the
                // profile rather than re-derived, so the printed table and the
                // asserted number are one measurement.
                let encode = Inkling2DeviceKernelTests.encodeMilliseconds(result.table)
                encodes[arm.name, default: []].append(encode)
                print(String(
                    format: "inkling2 catalog table: round %d %@: %.2f ms/position, %@",
                    round, arm.name, result.ms, result.table
                ))
            }
        }
        let medians = arms.map { arm -> (String, Double, Double) in
            let walls = (measured[arm.name] ?? []).sorted()
            let encodings = (encodes[arm.name] ?? []).sorted()
            return (arm.name, walls[walls.count / 2], encodings[encodings.count / 2])
        }
        for (name, wall, encode) in medians {
            print(String(
                format: "inkling2 catalog table: %@ median %.2f ms/position, encode %.3f ms",
                name, wall, encode
            ))
        }
        let baseline = try XCTUnwrap(medians.first { $0.0 == "baseline" })
        let both = try XCTUnwrap(medians.first { $0.0 == "both" })
        let table = try XCTUnwrap(medians.first { $0.0 == "table" })
        let header = try XCTUnwrap(medians.first { $0.0 == "header" })
        print(String(
            format: "inkling2 catalog table: the position %.2f -> %.2f ms, saving %.2f ms "
                + "(%.1f%%); encode %.3f -> %.3f ms (table %.3f, header %.3f)",
            baseline.1, both.1, baseline.1 - both.1, 100 * (baseline.1 - both.1) / baseline.1,
            baseline.2, both.2, table.2, header.2
        ))
        XCTAssertGreaterThan(
            baseline.2 - both.2, 0.10,
            "a packed table plus a header must cut at least 0.10 ms of the ~0.45 they name: "
                + String(format: "%.3f -> %.3f ms", baseline.2, both.2)
        )
        XCTAssertGreaterThan(
            baseline.1 - both.1, 0,
            "the two lookups must not cost a position: "
                + String(format: "%.2f -> %.2f ms", baseline.1, both.1)
        )
    }

    // MARK: The unembedding's precision

    /// What a quantized unembedding is worth to a walk, and whether it changes
    /// the answer.
    ///
    /// The head is 921.9 MB of BF16 read in full once per decoded position -- the
    /// last item above 1.4 ms outside the schedule's device window, and the one
    /// tensor the FP8 store deliberately left alone until this slice. Isolated,
    /// the store's format takes the dispatch from 1.8 ms to 1.0-1.1 (the
    /// published shape, every lane count from 32 to 256, batched windows and a
    /// rotated arm order). This case is the part the isolated probe cannot be:
    /// the head runs ONCE per position on a real 1,032-position walk, after a
    /// 24 ms schedule, and its values are the logits the sampler decides from.
    ///
    /// So the gate is the DECISION, position by position, and the number beside
    /// it is the margin it was decided by: the top-1's distance to the runner-up
    /// on both arms, the smallest of those, and the drift of the top-1. A drift
    /// below every margin is what makes the identical token a measurement rather
    /// than a coincidence.
    ///
    /// **The gate FAILS, and that is the slice's result**: one greedy token of
    /// 1,032 moves (position 14, 220 -> 149884) at a position whose BF16 lead is
    /// **0.004**, against a worst top-1 drift of **0.466**. So the seam ships
    /// OFF and this case is the baseline a future exact form has to beat: it
    /// asserts that every moved token moved inside a margin the arm's own drift
    /// can reach (a kernel defect that moved a wide-margin decision fails), that
    /// the shipped seam is the refused one, and that the 0.74 ms the form is
    /// worth is real.
    ///
    /// Opt-in: `touch /tmp/dynamoe_inkling2_quantized_head`, `-O` only; about
    /// 150 s (five walks of 1,032 positions).
    func testWhatTheQuantizedHeadIsWorthToAWalk() throws {
        let marker = "/tmp/dynamoe_inkling2_quantized_head"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("opt-in: touch \(marker) (the quantized head's walk A/B)")
        }
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let seed = try tokenizer.encode(
            text: "The quick brown fox jumps over the lazy dog, and the dog does not mind it at all."
        ).map { Int($0) }
        let window = config.slidingWindowSize
        XCTAssertEqual(window, 1_024)
        let positions = window + 8
        let ids = (0..<positions).map { seed[$0 % seed.count] }

        let shippedSeam = Inkling2MetalForward.quantizesHead
        let forward = try Inkling2CPUForward(
            config: config, weights: source,
            options: Inkling2ForwardOptions(maxPositions: positions, kvStorage: .float32)
        )
        let executor = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: deviceWeights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: positions, storage: .float32
        )
        defer {
            forward.visitRunner = nil
            forward.positionRunner = nil
            forward.headRunner = nil
            executor.removeExpertArena()
            Inkling2MetalForward.quantizesHead = shippedSeam
        }
        _ = try inkling2InstallExpertArenas(
            executor: executor, weights: deviceWeights, summary: summary,
            snapshot: snapshot, config: config, catalog: catalog,
            positions: positions, kvElementBytes: Inkling2KVStorage.float32.bytesPerElement
        )
        let store = try Inkling2QuantizedProjections.build(
            device: device, queue: queue, library: library,
            weights: deviceWeights, config: config, includesHead: true
        )
        executor.quantizedProjections = store
        let headEntry = try XCTUnwrap(
            store.entry(.lmHead, layer: Inkling2QuantizedProjections.headLayer),
            "the store must hold the head: it is in `sources`"
        )
        print(
            "inkling2 quantized head: store \(store.bytes) B in "
                + String(format: "%.0f", store.seconds * 1_000) + " ms, head entry "
                + "\(headEntry.rows)x\(headEntry.columns)"
        )

        let profiledPositions = 24
        let profiledFrom = positions - profiledPositions

        struct Arm {
            let name: String
            let quantized: Bool
        }
        let arms = [
            Arm(name: "bf16", quantized: false),
            Arm(name: "fp8", quantized: true),
        ]

        struct Result {
            let ms: Double
            let headMS: Double
            let tokens: [Int]
            let margins: [(maximum: Float, runnerUp: Float)]
            let table: String
        }

        /// One walk with the head bound the arm's way. Every position's head is
        /// timed around its own dispatch, so the share is measured on the turn's
        /// path and not from an isolated table.
        func walk(_ arm: Arm) throws -> Result {
            Inkling2MetalForward.quantizesHead = arm.quantized
            forward.reset()
            forward.visitRunner = nil
            forward.positionRunner = { position, embedding in
                try executor.runPosition(
                    embedding, position: position, workspace: workspace,
                    profile: position >= profiledFrom ? executor.visitProfile : nil
                )
            }
            var headNanoseconds: UInt64 = 0
            var margins: [(maximum: Float, runnerUp: Float)] = []
            margins.reserveCapacity(positions)
            forward.headRunner = { hidden in
                let began = DispatchTime.now().uptimeNanoseconds
                let logits = try executor.headLogits(hidden: hidden, workspace: workspace)
                headNanoseconds &+= DispatchTime.now().uptimeNanoseconds &- began
                var maximum = -Float.infinity
                var runnerUp = -Float.infinity
                for value in logits {
                    if value > maximum {
                        runnerUp = maximum
                        maximum = value
                    } else if value > runnerUp {
                        runnerUp = value
                    }
                }
                margins.append((maximum, runnerUp))
                return logits
            }
            executor.visitProfile.reset()
            var tokens: [Int] = []
            tokens.reserveCapacity(positions)
            let began = DispatchTime.now().uptimeNanoseconds
            for (position, id) in ids.enumerated() {
                let logits = try forward.forwardToken(token: UInt32(id), position: position)
                var token = 0
                var best = -Float.infinity
                for (index, value) in logits.enumerated() where value > best {
                    best = value
                    token = index
                }
                tokens.append(token)
            }
            let ms = Double(DispatchTime.now().uptimeNanoseconds - began) / 1e6 / Double(positions)
            let schedule = executor.visitProfile.timing(.positionSchedule)
            let count = Double(profiledPositions)
            let table = String(
                format: "schedule %.2f = encode %.2f + drain %.2f (device %.2f)",
                Double(schedule.wallNanoseconds) / count / 1_000_000,
                Double(schedule.encodeNanoseconds) / count / 1_000_000,
                Double(schedule.drainNanoseconds) / count / 1_000_000,
                Double(schedule.deviceNanoseconds) / count / 1_000_000
            )
            return Result(
                ms: ms,
                headMS: Double(headNanoseconds) / 1e6 / Double(positions),
                tokens: tokens, margins: margins, table: table
            )
        }

        _ = try walk(arms[1])
        var measured: [String: [Double]] = [:]
        var heads: [String: [Double]] = [:]
        var baselineTokens: [Int] = []
        var baselineMargins: [(maximum: Float, runnerUp: Float)] = []
        for round in 0..<2 {
            let order = round == 0 ? Array(arms.indices) : Array(arms.indices.reversed())
            for index in order {
                let arm = arms[index]
                let result = try walk(arm)
                var moved = 0
                var firstMoved = ""
                var smallestMargin: Float = .infinity
                var worstMaximumDrift: Float = 0
                var worstGapDrift: Float = 0
                for margin in result.margins {
                    smallestMargin = Swift.min(smallestMargin, margin.maximum - margin.runnerUp)
                }
                if arm.name == "bf16" {
                    baselineTokens = result.tokens
                    baselineMargins = result.margins
                    var under05 = 0, under10 = 0, under25 = 0, under50 = 0
                    for margin in result.margins {
                        let gap = margin.maximum - margin.runnerUp
                        if gap < 0.05 { under05 += 1 }
                        if gap < 0.10 { under10 += 1 }
                        if gap < 0.25 { under25 += 1 }
                        if gap < 0.50 { under50 += 1 }
                    }
                    print(String(
                        format: "inkling2 quantized head: round %d bf16: smallest margin %.3f; "
                            + "positions under 0.05 / 0.10 / 0.25 / 0.50 of top-1 lead: "
                            + "%d / %d / %d / %d of %d",
                        round, smallestMargin, under05, under10, under25, under50, positions
                    ))
                } else {
                    for (position, pair) in zip(baselineTokens, result.tokens).enumerated()
                    where pair.0 != pair.1 {
                        moved += 1
                        if firstMoved.isEmpty {
                            firstMoved = "position \(position): \(pair.0) -> \(pair.1)"
                        }
                    }
                    for (position, pair) in result.margins.enumerated()
                    where position < baselineMargins.count {
                        let base = baselineMargins[position]
                        smallestMargin = Swift.min(
                            smallestMargin, Swift.min(base.maximum - base.runnerUp,
                                                      pair.maximum - pair.runnerUp)
                        )
                        worstMaximumDrift = Swift.max(
                            worstMaximumDrift, abs(pair.maximum - base.maximum)
                        )
                        worstGapDrift = Swift.max(
                            worstGapDrift,
                            abs((pair.maximum - pair.runnerUp) - (base.maximum - base.runnerUp))
                        )
                    }
                    print(String(
                        format: "inkling2 quantized head: round %d fp8: %d of %d greedy tokens "
                            + "moved, smallest margin %.3f, worst top-1 drift %.2e, worst gap "
                            + "drift %.2e%@",
                        round, moved, positions, smallestMargin, worstMaximumDrift,
                        worstGapDrift, firstMoved.isEmpty ? "" : "; first " + firstMoved
                    ))
                    // The gate FAILED (the plan's slice-62 record): one token of
                    // 1,032 moves. What must hold is WHY it moved -- inside the
                    // margin the arm's own error can reach, never a decision the
                    // precision had nothing to do with. A kernel defect that moved
                    // a token the drift could not explain fails here.
                    for (position, pair) in zip(baselineTokens, result.tokens).enumerated()
                    where pair.0 != pair.1 {
                        let base = baselineMargins[position]
                        let drift = abs(result.margins[position].maximum - base.maximum)
                        XCTAssertLessThanOrEqual(
                            base.maximum - base.runnerUp, drift,
                            "position \(position) moved at a margin wider than the arm's drift"
                        )
                    }
                }
                measured[arm.name, default: []].append(result.ms)
                heads[arm.name, default: []].append(result.headMS)
                print(String(
                    format: "inkling2 quantized head: round %d %@: %.2f ms/position, "
                        + "head %.3f ms, %@",
                    round, arm.name, result.ms, result.headMS, result.table
                ))
                XCTAssertEqual(result.margins.count, positions, "\(arm.name) margins")
                var negative = 0
                for margin in result.margins where margin.maximum < margin.runnerUp {
                    negative += 1
                }
                XCTAssertEqual(negative, 0, "\(arm.name): top-1 must stay ahead of runner-up")
            }
        }
        func median(_ values: [Double]) -> Double {
            let sorted = values.sorted()
            return sorted[sorted.count / 2]
        }
        // The seam ships OFF because the gate above failed; a probe that ran
        // with it on is a measurement of a form this port refuses to run.
        XCTAssertFalse(
            shippedSeam,
            "the FP8 head's answer gate fails, so the shipped head is BF16"
        )
        let bf16Wall = median(measured["bf16"] ?? [])
        let fp8Wall = median(measured["fp8"] ?? [])
        let bf16Head = median(heads["bf16"] ?? [])
        let fp8Head = median(heads["fp8"] ?? [])
        print(String(
            format: "inkling2 quantized head: the position %.2f -> %.2f ms, saving %.2f ms "
                + "(%.1f%%); the head %.3f -> %.3f ms, saving %.3f ms",
            bf16Wall, fp8Wall, bf16Wall - fp8Wall, 100 * (bf16Wall - fp8Wall) / bf16Wall,
            bf16Head, fp8Head, bf16Head - fp8Head
        ))
        XCTAssertGreaterThan(
            bf16Head - fp8Head, 0.4,
            "the store's head halves the largest read of a position: "
                + String(format: "%.3f -> %.3f ms", bf16Head, fp8Head)
        )
        XCTAssertGreaterThan(
            bf16Wall - fp8Wall, 0,
            "the quantized head must not cost a position: "
                + String(format: "%.2f -> %.2f ms", bf16Wall, fp8Wall)
        )
    }

    // MARK: A prefill, which is still a walk

    /// Slice 64: what the FIRST token of a prompt costs, in the form a turn runs.
    ///
    /// The console budget is a DECODED position (25.65-25.66 ms on the
    /// round-free expert rule slice 66 shipped) and a prefill's own figure was
    /// never taken in the shipped form before slice 64 -- it reads
    /// **23.53-23.63 ms a position, i.e. 23.5-23.6 s per 1,000 prompt tokens**,
    /// which is the decoded budget minus the head. `forwardBlockPositions`
    /// takes its `positionRunner` branch whenever a device half is installed, so
    /// a chunk of eight is eight single-position schedules in a row: slice 50's
    /// `wantsLogits` saves the seven unread heads and nothing else. This case
    /// measures that claim rather than reading it -- the position runner is
    /// COUNTED, so a prefill that ever batches fails here -- and prices the two
    /// regimes a prompt spans: eight positions from a reset (attention over one
    /// to eight rows) and eight past the published window (attention over
    /// 1,024), which is what most of a real prompt costs.
    func testWhereAPrefillsFirstTokenCostsOnThePublishedCheckpoint() throws {
        let marker = "/tmp/dynamoe_inkling2_prefill_price"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("opt-in: touch \(marker) (the prefill's first token)")
        }
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let deviceWeights = try Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let seed = try tokenizer.encode(
            text: "A prefill is still a walk until a block of positions shares one weight read."
        ).map { Int($0) }
        let window = config.slidingWindowSize
        XCTAssertEqual(window, 1_024)
        let positions = window + 16
        let ids = (0..<positions).map { seed[$0 % seed.count] }

        let forward = try Inkling2CPUForward(
            config: config, weights: source,
            options: Inkling2ForwardOptions(maxPositions: positions, kvStorage: .float32)
        )
        let executor = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: deviceWeights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: positions, storage: .float32
        )
        defer {
            forward.visitRunner = nil
            forward.positionRunner = nil
            forward.headRunner = nil
            executor.removeExpertArena()
        }
        _ = try inkling2InstallExpertArenas(
            executor: executor, weights: deviceWeights, summary: summary,
            snapshot: snapshot, config: config, catalog: catalog,
            positions: positions, kvElementBytes: Inkling2KVStorage.float32.bytesPerElement
        )
        let store = try Inkling2QuantizedProjections.build(
            device: device, queue: queue, library: library,
            weights: deviceWeights, config: config
        )
        executor.quantizedProjections = store
        // The shipped form: a whole-set arena is what lets one position run its
        // whole schedule in ONE command buffer, and the turn only installs the
        // position runner when this answers true.
        XCTAssertTrue(
            try executor.canRunPositionSchedule(),
            "the shipped prefill form needs the whole-set arena"
        )

        var positionCalls = 0
        var positionMilliseconds: [Double] = []
        var profilePositions = false
        forward.positionRunner = { position, embedding in
            let began = DispatchTime.now().uptimeNanoseconds
            let result = try executor.runPosition(
                embedding, position: position, workspace: workspace,
                profile: profilePositions ? executor.visitProfile : nil
            )
            positionMilliseconds.append(
                Double(DispatchTime.now().uptimeNanoseconds - began) / 1e6
            )
            positionCalls += 1
            return result
        }
        var headCalls = 0
        forward.headRunner = { hidden in
            headCalls += 1
            return try executor.headLogits(hidden: hidden, workspace: workspace)
        }

        // One discarded position warms the clock and the caches: a first pass on
        // an idle GPU reads several times slow (slice 62's trap).
        _ = try forward.forwardToken(token: UInt32(ids[0]), position: 0)

        // Arm one: eight positions from a reset.
        forward.reset()
        positionCalls = 0
        headCalls = 0
        positionMilliseconds.removeAll()
        let shortLogits = try forward.forwardPrefillRecording(
            tokenIds: Array(ids[0..<8]), startingAt: 0
        )
        let shortMilliseconds = positionMilliseconds
        XCTAssertEqual(positionCalls, 8, "a prefill chunk is one schedule per position, not a block")
        XCTAssertEqual(headCalls, 1, "the prefill form asks only the last position for logits")
        XCTAssertEqual(shortLogits.count, config.unpaddedVocabSize)
        XCTAssertTrue(shortLogits.allSatisfy { $0.isFinite })
        let shortMean = shortMilliseconds.reduce(0, +) / Double(shortMilliseconds.count)
        print(
            "🔎 [inkling2 prefill] short: 8 positions in "
                + String(format: "%.2f", shortMilliseconds.reduce(0, +)) + " ms = "
                + String(format: "%.2f", shortMean) + " ms/position ("
                + String(format: "%.2f", shortMilliseconds.first ?? 0) + " first, "
                + String(format: "%.2f", shortMilliseconds.last ?? 0) + " eighth)"
        )

        // Arm two: the whole window in the turn's own chunk of eight. The chunk
        // that LANDS on the window is profiled and the one after it is timed
        // unprofiled -- the instrument's own records would otherwise be inside
        // the wall it measures.
        forward.reset()
        positionCalls = 0
        headCalls = 0
        positionMilliseconds.removeAll()
        let began = CFAbsoluteTimeGetCurrent()
        var at = 0
        while at < positions {
            let end = min(at + 8, positions)
            profilePositions = at == window
            _ = try forward.forwardPrefillRecording(
                tokenIds: Array(ids[at..<end]), startingAt: at
            )
            profilePositions = false
            at = end
        }
        let seconds = CFAbsoluteTimeGetCurrent() - began
        let atWindow = Array(positionMilliseconds.suffix(8))
        XCTAssertEqual(positionCalls, positions, "every prompt position runs its own schedule")
        XCTAssertEqual(headCalls, positions / 8)
        XCTAssertTrue(atWindow.allSatisfy { $0 > 0 })
        let mean = Double(seconds) * 1_000 / Double(positions)
        let windowMean = atWindow.reduce(0, +) / Double(atWindow.count)
        print(
            "🔎 [inkling2 prefill] window: \(positions) positions in "
                + String(format: "%.3f", seconds) + " s = "
                + String(format: "%.2f", mean) + " ms/position; the eight at the "
                + "window " + String(format: "%.2f", windowMean) + " ms/position"
        )
        print(
            "🔎 [inkling2 prefill] the eight at the window: "
                + atWindow.map { String(format: "%.2f", $0) }.joined(separator: " ")
        )
        let schedule = executor.visitProfile.timing(.positionSchedule)
        let scheduleCount = Double(8)
        print(
            "🔎 [inkling2 prefill] schedule at the window: "
                + String(format: "%.2f", Double(schedule.wallNanoseconds) / scheduleCount / 1e6)
                + " ms/position = encode "
                + String(format: "%.2f", Double(schedule.encodeNanoseconds) / scheduleCount / 1e6)
                + " + drain "
                + String(format: "%.2f", Double(schedule.drainNanoseconds) / scheduleCount / 1e6)
                + " (device "
                + String(format: "%.2f", Double(schedule.deviceNanoseconds) / scheduleCount / 1e6)
                + ")"
        )
        print(
            "🔎 [inkling2 prefill] the first token of a \(positions)-token prompt: "
                + String(format: "%.2f", Double(seconds)) + " s, i.e. "
                + String(format: "%.1f", Double(seconds) * 1_000 / Double(positions))
                + " s per 1,000 prompt tokens"
        )
        // The head is one read per CHUNK and the chunk is eight, so a prefill of
        // a thousand tokens pays the 922 MB table 130 times, not 1,040.
        XCTAssertGreaterThan(seconds, 0)
    }

    // MARK: A block of positions, two in flight

    /// Slice 67: does a prefill that keeps two positions in flight answer the
    /// serial walk's numbers?
    ///
    /// The pipeline changes WHEN the host encodes, not what the GPU runs: the
    /// same schedule, the same dispatches, the same one queue. That makes the
    /// gate a bit comparison rather than a tolerance -- a second buffer in
    /// flight that aliased a workspace, a position mirror or a convolution
    /// history would move this -- and the timing is printed beside it because
    /// the whole point is that one of the two arms pays 1.42 ms of host encode
    /// per position that the other does not.
    ///
    /// Every round resets the sequence, so both arms walk the same prompt from
    /// position 0, and the arm order alternates because a fresh process's first
    /// pass is 1.3-1.6x fast in whichever direction it runs first (slice 53).
    ///
    /// The DEFERRED arm this case was written for is gone from the build: it was
    /// 2.77-4.09 ms of a 23.6-25.2 ms position and it diverged from the walk in
    /// five of nine rounds, so `runPositions` waits every position now. What is
    /// left asserts the arm that ships.
    func testAPipelinedPrefillIsTheSerialWalk() throws {
        let marker = "/tmp/dynamoe_inkling2_prefill_pipeline"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("opt-in: touch \(marker) (the pipelined prefill)")
        }
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let deviceWeights = try Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let seed = try tokenizer.encode(
            text: "A prefill keeps two positions in flight so its host encode rides the GPU."
        ).map { Int($0) }
        let positions = config.slidingWindowSize + 16
        let ids = (0..<positions).map { seed[$0 % seed.count] }

        let forward = try Inkling2CPUForward(
            config: config, weights: source,
            options: Inkling2ForwardOptions(maxPositions: positions, kvStorage: .float32)
        )
        let executor = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: deviceWeights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: positions, storage: .float32
        )
        defer {
            forward.visitRunner = nil
            forward.positionRunner = nil
            forward.positionsRunner = nil
            forward.headRunner = nil
            executor.removeExpertArena()
        }
        _ = try inkling2InstallExpertArenas(
            executor: executor, weights: deviceWeights, summary: summary,
            snapshot: snapshot, config: config, catalog: catalog,
            positions: positions, kvElementBytes: Inkling2KVStorage.float32.bytesPerElement
        )
        executor.quantizedProjections = try Inkling2QuantizedProjections.build(
            device: device, queue: queue, library: library,
            weights: deviceWeights, config: config
        )
        XCTAssertTrue(
            try executor.canRunPositionSchedule(),
            "the block prefill needs the whole-set arena the serial one needs"
        )

        forward.headRunner = { hidden in
            try executor.headLogits(hidden: hidden, workspace: workspace)
        }

        enum Arm: String, CaseIterable {
            /// One position at a time, each its own schedule: slice 64's form.
            case serial
            /// The same schedule driven by the block form, TWO workspaces
            /// alternating, every position waited.
            case block

            var installsBlockRunner: Bool { self == .block }
        }
        // Slice 67's own driver, with slice 69's chunk seam pinned OFF: this case
        // asserts bit-identity, and a chunk's slot kernels are a different
        // reduction order (1.1e-06 over a whole prompt, `testAChunkOfEight…`).
        Inkling2MetalForward.batchesPrefillProjections = false
        func install(_ arm: Arm) {
            if arm.installsBlockRunner {
                forward.positionRunner = nil
                forward.positionsRunner = { embeddings, offsets, wantsLogits in
                    try executor.runPositions(
                        embeddings: embeddings, positions: offsets,
                        workspace: workspace, storage: .float32,
                        wantsOutput: wantsLogits
                    )
                }
            } else {
                forward.positionsRunner = nil
                forward.positionRunner = { position, embedding in
                    try executor.runPosition(
                        embedding, position: position, workspace: workspace
                    )
                }
            }
        }
        /// One whole prompt in the turn's own chunk of eight, returning every
        /// chunk's last-position logits in order.
        func walk(_ arm: Arm) throws -> (logits: [Float], seconds: Double) {
            install(arm)
            forward.reset()
            var collected: [Float] = []
            let began = CFAbsoluteTimeGetCurrent()
            var at = 0
            while at < positions {
                let end = min(at + 8, positions)
                let chunk = try forward.forwardPrefillRecording(
                    tokenIds: Array(ids[at..<end]), startingAt: at
                )
                collected.append(contentsOf: chunk)
                at = end
            }
            return (collected, CFAbsoluteTimeGetCurrent() - began)
        }

        // One discarded prompt per arm: the first pass in a process is 1.3-1.6x
        // fast, and the pipelined arm's partner workspace is allocated inside
        // it.
        for arm in Arm.allCases { _ = try walk(arm) }

        var walls: [Arm: [Double]] = [.serial: [], .block: []]
        var digests: [Arm: [Float]] = [:]
        for round in 0..<3 {
            let order: [Arm] = round % 2 == 0 ? [.serial, .block] : [.block, .serial]
            for arm in order {
                let result = try walk(arm)
                walls[arm, default: []].append(result.seconds)
                if round == 0 { digests[arm] = result.logits }
                // The identity is per ROUND, not per arm: a replay that
                // diverged in round 2 is as wrong as one that diverged in round 0.
                let reference = digests[.serial] ?? result.logits
                var worst: Float = 0
                var worstAt = -1
                var moved = 0
                var firstAt = -1
                for index in result.logits.indices where index < reference.count {
                    let delta = abs(result.logits[index] - reference[index])
                    if delta > worst { worst = delta; worstAt = index }
                    if delta != 0 {
                        moved += 1
                        if firstAt < 0 { firstAt = index }
                    }
                }
                print(
                    "🔎 [inkling2 prefill pipeline] round \(round) \(arm.rawValue): "
                        + "\(moved) of \(result.logits.count) values differ, worst "
                        + String(format: "%.3e", worst) + " at \(worstAt), first at \(firstAt)"
                )
                XCTAssertLessThan(
                    worst, 1e-6,
                    "the \(arm.rawValue) arm must answer the serial walk's logits, "
                        + "round \(round)"
                )
            }
        }
        for (index, counters) in executor.arenaStatistics.enumerated()
        where counters.misses > 0 || counters.evictions > 0 {
            print(
                "🔎 [inkling2 prefill pipeline] arena \(index): hits \(counters.hits), "
                    + "misses \(counters.misses), evictions \(counters.evictions), "
                    + "capacity \(executor.expertArenas[index].arena.capacity)"
            )
        }
        func mean(_ arm: Arm) -> Double {
            let rounds = walls[arm] ?? []
            guard !rounds.isEmpty else { return 0 }
            return rounds.reduce(0, +) / Double(rounds.count) * 1_000 / Double(positions)
        }
        let serial = mean(.serial)
        let block = mean(.block)
        for (label, value) in [("serial", serial), ("block", block)] {
            print(
                "🔎 [inkling2 prefill pipeline] \(label) "
                    + String(format: "%.2f", value) + " ms/position; saving against "
                    + "serial " + String(format: "%.2f", serial - value) + " ms ("
                    + String(format: "%.1f", 100 * (serial - value) / serial) + "%), TTFT "
                    + String(format: "%.2f", serial * Double(positions) / 1_000) + " -> "
                    + String(format: "%.2f", value * Double(positions) / 1_000)
                    + " s per \(positions)"
            )
        }
        print(
            "🔎 [inkling2 prefill pipeline] the rounds: serial "
                + (walls[.serial] ?? []).map { String(format: "%.3f", $0) }.joined(separator: " ")
                + " | block "
                + (walls[.block] ?? []).map { String(format: "%.3f", $0) }.joined(separator: " ")
        )
        XCTAssertEqual(
            digests[.block]?.count ?? 0, digests[.serial]?.count ?? -1,
            "both arms must answer every chunk"
        )
        XCTAssertGreaterThan(block, 0, "the block driver still runs every visit")
    }

    // MARK: Sharing one projection's weight across a block

    /// Slice 64: what sharing a projection's weight across eight positions is
    /// worth, at the published shapes and in the precision the store ships.
    ///
    /// Slice 10 measured `bf16_gemv_rows8` against eight single-position
    /// dispatches at 4.9-8.3x on this checkpoint's projection shapes, and the
    /// walk has shipped the FP8 store since slice 57 -- whose kernel has a
    /// positions axis but NO weight-stationary form: `positions: 8` dispatches
    /// `rows * 8` threadgroups, one per (row, position), so it re-reads every
    /// weight row eight times. This case prices the three forms that exist side
    /// by side, each in ONE command buffer with a window long enough that the
    /// clock is settled (slice 62's trap: a one-dispatch window measures the
    /// clock, not the arm), and checks every batched output against the eight
    /// single-position dispatches it replaces.
    func testWhatSharingAProjectionsWeightWouldBeWorthToAPrefill() throws {
        let marker = "/tmp/dynamoe_inkling2_projection_batch"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("opt-in: touch \(marker) (the projection's block forms)")
        }
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let deviceWeights = try Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let forward = try Inkling2CPUForward(
            config: config, weights: source,
            options: Inkling2ForwardOptions(maxPositions: 8, kvStorage: .float32)
        )
        let executor = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: deviceWeights, host: forward
        )
        executor.gemvFormOverride = nil
        let store = try Inkling2QuantizedProjections.build(
            device: device, queue: queue, library: library,
            weights: deviceWeights, config: config
        )
        print(
            "🔎 [inkling2 batch] store: \(store.bytes / 1_048_576) MB in "
                + String(format: "%.0f", store.seconds * 1_000) + " ms"
        )

        enum Arm: String, CaseIterable {
            /// Eight dispatches of the store's per-position kernel: the walk.
            case fp8Walk
            /// The SAME kernel in one dispatch, one threadgroup per
            /// (row, position) -- the form that re-reads the weight eight times.
            case fp8Batched
            /// The store's slot kernel: one threadgroup per row, eight
            /// positions, the weight and its decode table paid once.
            case fp8Slot
            case bf16Walk
            case bf16Slot
            var fp8: Bool {
                self == .fp8Walk || self == .fp8Batched || self == .fp8Slot
            }
            var batched: Bool { self == .fp8Slot || self == .bf16Slot }
        }
        struct Shape {
            let role: Inkling2TensorRole
            let rows: Int
            let columns: Int
        }
        // The three largest of the six the store and the shard both carry.
        let shapes = [
            Shape(role: .attnWqDu, rows: 3_072, columns: 2_304),
            Shape(role: .attnWoUd, rows: 2_304, columns: 3_072),
            Shape(role: .attnWkDv, rows: 1_024, columns: 2_304),
        ]
        let blockPositions = 8

        for shape in shapes {
            let inputCount = blockPositions * shape.columns
            let outputCount = blockPositions * shape.rows
            let input = try XCTUnwrap(device.makeBuffer(
                length: inputCount * MemoryLayout<Float>.stride,
                options: .storageModeShared
            ))
            let output = try XCTUnwrap(device.makeBuffer(
                length: outputCount * MemoryLayout<Float>.stride,
                options: .storageModeShared
            ))
            // Both signs and a wide range, so a wrong row or a dropped block
            // cannot cancel: the same fixture every kernel case in this class uses.
            let inputPointer = input.contents().bindMemory(to: Float.self, capacity: inputCount)
            for index in 0..<inputCount {
                let mixed = (index &* 37 &+ 11) % 23
                inputPointer[index] = Float(mixed - 11) / 7
            }

            /// One repeat of the arm's work over the SAME eight positions, and
            /// the encode is inside the clock because a caller pays it.
            func encode(_ arm: Arm, repeats: Int, into buffer: MTLBuffer) throws {
                executor.quantizedProjections = arm.fp8 ? store : nil
                guard let command = queue.makeCommandBuffer(),
                      let encoder = command.makeComputeCommandEncoder() else {
                    throw Inkling2ForwardError.unsupported("no command buffer")
                }
                let arena = executor.scalarArena()
                for _ in 0..<repeats {
                    switch arm {
                    case .fp8Batched:
                        // The per-position kernel with the token axis, which is
                        // what `positions: 8` meant before the slot form: a test
                        // cannot reach it through `gemm` any more, and the A/B
                        // needs both.
                        guard let entry = store.entry(shape.role, layer: 0) else {
                            throw Inkling2ForwardError.shapeMismatch(
                                "the store has no \(shape.role.rawValue) entry"
                            )
                        }
                        Inkling2MetalForward.encodeFP8Projection(
                            encoder,
                            pipeline: try executor.pipeline(Inkling2MetalForward.fp8ProjectionKernelName),
                            store: store, weightOffset: entry.weightOffset,
                            scaleOffset: entry.scaleOffset,
                            input: input, inputOffset: 0,
                            output: buffer, outputOffset: 0,
                            rows: shape.rows, columns: shape.columns,
                            positions: blockPositions, slotPositions: 1,
                            lanes: Inkling2MetalForward.fp8ProjectionLanes, arena: arena
                        )
                    case .fp8Slot, .bf16Slot:
                        try executor.gemm(
                            encoder: encoder, role: shape.role, layer: 0,
                            input: input, inputOffset: 0,
                            output: buffer, outputOffset: 0,
                            rows: shape.rows, columns: shape.columns,
                            positions: blockPositions, arena: arena
                        )
                    case .fp8Walk, .bf16Walk:
                        for position in 0..<blockPositions {
                            try executor.gemm(
                                encoder: encoder, role: shape.role, layer: 0,
                                input: input,
                                inputOffset: position * shape.columns * MemoryLayout<Float>.stride,
                                output: buffer,
                                outputOffset: position * shape.rows * MemoryLayout<Float>.stride,
                                rows: shape.rows, columns: shape.columns,
                                positions: 1, arena: arena
                            )
                        }
                    }
                }
                encoder.endEncoding()
                command.commit()
                command.waitUntilCompleted()
                if let error = command.error { throw error }
                arena.clear()
            }

            func milliseconds(_ arm: Arm, repeats: Int) throws -> Double {
                let began = DispatchTime.now().uptimeNanoseconds
                try encode(arm, repeats: repeats, into: output)
                return Double(DispatchTime.now().uptimeNanoseconds - began) / 1e6
            }

            // A window long enough to settle the clock, and FIXED rather than
            // calibrated: a calibration taken from one repeat measures the clock
            // it is trying to avoid (two runs of this case asked for 27 and 78
            // repeats off the same shapes and spread 26% against 9%). 256 sets is
            // 2,048 dispatches in the walk arm and 256 in a batched one, i.e.
            // 12-36 ms a window at these shapes.
            let repeats = 256

            // Round one is DISCARDED: a shape's first window is the one that
            // catches the clock after the previous shape's arms, and two
            // processes put the same shape 2.5x apart on it (slice 62's trap).
            // Five measured rounds with the arm order rotated, and the median of
            // them, is the number quoted.
            var samples: [Arm: [Double]] = [:]
            for round in 0..<6 {
                let order: [Arm] = round % 2 == 0
                    ? Arm.allCases : Array(Arm.allCases.reversed())
                for arm in order {
                    samples[arm, default: []].append(try milliseconds(arm, repeats: repeats))
                }
            }
            func median(_ arm: Arm) -> Double {
                let measured = Array((samples[arm] ?? []).dropFirst())
                let sorted = measured.sorted()
                return sorted.isEmpty ? 0 : sorted[sorted.count / 2] / Double(repeats)
            }
            let fp8WalkRounds = (samples[.fp8Walk] ?? []).map { $0 / Double(repeats) }
            print(
                "🔎 [inkling2 batch] \(shape.role.rawValue): the fp8 walk by round "
                    + fp8WalkRounds.map { String(format: "%.3f", $0) }.joined(separator: " ")
                    + " ms per eight-position set, \(repeats) repeats a window"
            )

            // Every batched form checked against the eight dispatches it
            // replaces: the FP8 one must be the SAME kernel per (row, position)
            // and therefore bit-identical, and the BF16 slot re-associates the
            // four values of a block so it is held to a relative bar.
            func runOnce(_ arm: Arm) throws -> [Float] {
                try encode(arm, repeats: 1, into: output)
                let count = outputCount
                let pointer = output.contents().bindMemory(to: Float.self, capacity: count)
                return Array(UnsafeBufferPointer(start: pointer, count: count))
            }
            let fp8Walk = try runOnce(.fp8Walk)
            let fp8Batched = try runOnce(.fp8Batched)
            let fp8Slot = try runOnce(.fp8Slot)
            let bf16Walk = try runOnce(.bf16Walk)
            let bf16Slot = try runOnce(.bf16Slot)
            func worstRelative(_ lhs: [Float], _ rhs: [Float]) -> Double {
                var worst = 0.0
                var scale = 0.0
                for index in lhs.indices {
                    worst = Swift.max(worst, Double(abs(lhs[index] - rhs[index])))
                    scale = Swift.max(scale, Double(abs(lhs[index])))
                }
                return scale > 0 ? worst / scale : worst
            }
            XCTAssertEqual(
                fp8Batched, fp8Walk,
                "the per-position kernel in one dispatch is the same arithmetic per position"
            )
            let fp8SlotDrift = worstRelative(fp8Slot, fp8Walk)
            XCTAssertLessThan(
                fp8SlotDrift, 1e-4,
                "the FP8 slot form re-associates the block, so it is the walk's dot product "
                    + "to rounding"
            )
            let slotDrift = worstRelative(bf16Slot, bf16Walk)
            XCTAssertLessThan(slotDrift, 1e-4, "the BF16 slot form must be the walk's dot product")
            let precisionDrift = worstRelative(fp8Walk, bf16Walk)
            // 2.2-2.8e-2 on a fixture that spans +-11/7: an E4M3 row's block
            // scale is chosen for the row's own amax, and slice 62 measured the
            // same 2.83e-2 on the head's real values, so the bar is the form's
            // rounding and not a claim about the model.
            XCTAssertLessThan(precisionDrift, 5e-2, "the store's E4M3 rounding, at a 32x32 block")

            let weightBytes = Double(shape.rows * shape.columns)
            func rate(_ arm: Arm, bytes: Double) -> String {
                let seconds = median(arm) / 1_000
                let armBytes = arm.batched ? bytes : bytes * Double(blockPositions)
                let gbs = seconds > 0 ? armBytes / seconds / 1e9 : 0
                return String(format: "%.3f ms (%.0f GB/s)", median(arm), gbs)
            }
            print(
                "🔎 [inkling2 batch] \(shape.role.rawValue) \(shape.rows)x\(shape.columns): "
                    + "fp8 walk " + rate(.fp8Walk, bytes: weightBytes)
                    + " | fp8 per-position:8 " + rate(.fp8Batched, bytes: weightBytes)
                    + " | fp8 slot " + rate(.fp8Slot, bytes: weightBytes)
                    + " | bf16 walk " + rate(.bf16Walk, bytes: weightBytes * 2)
                    + " | bf16 slot " + rate(.bf16Slot, bytes: weightBytes * 2)
            )
            print(
                "🔎 [inkling2 batch] \(shape.role.rawValue): the per-position batched dispatch "
                    + String(format: "%.2fx", median(.fp8Walk) / Swift.max(1e-6, median(.fp8Batched)))
                    + " the eight-position walk, the FP8 slot "
                    + String(format: "%.2fx", median(.fp8Walk) / Swift.max(1e-6, median(.fp8Slot)))
                    + ", the BF16 slot "
                    + String(format: "%.2fx", median(.bf16Walk) / Swift.max(1e-6, median(.bf16Slot)))
                    + "; fp8 slot drift " + String(format: "%.1e", fp8SlotDrift)
                    + ", bf16 slot drift " + String(format: "%.1e", slotDrift)
                    + ", fp8 rounding " + String(format: "%.1e", precisionDrift)
            )
            XCTAssertGreaterThan(median(.fp8Walk), 0)
        }
        XCTAssertTrue(store.bytes > 0)
    }

    // MARK: What a chunk would share, at the cache state a real visit leaves

    /// Slice 68: the six dense projections at a REAL prefill visit's cache
    /// state, which is the one thing slice 64's table could not measure.
    ///
    /// Slice 64 ranked the forms in a fixed 256-set window with the arm order
    /// rotated, and that is the right way to rank two kernels: every arm meets
    /// the same weight warm. It is the wrong way to price a CHUNK, because a
    /// real visit does not leave the weight warm. Each position's six
    /// projections are separated from the next position's by that position's
    /// whole mixture -- 35.8 MB of expert slots -- so the eight re-reads of a
    /// 14.2 MB matrix are spread over 286 MB of expert traffic a visit.
    ///
    /// This probe keeps the form comparison and adds the interleave. Every arm
    /// runs 48 visits of a chunk of eight positions; inside a visit:
    ///
    ///   * `walkPressure` -- per position, the six projections as six
    ///     per-position dispatches, then that position's 35.8 MB of expert
    ///     bytes. This is the shipped shape.
    ///   * `slotPressure` -- the six projections as one eight-slot dispatch
    ///     each, then the eight positions' expert bytes. This is the shape a
    ///     chunk form would have.
    ///   * `walkBare` / `slotBare` -- the same two with no expert traffic,
    ///     i.e. slice 64's cache-warm case, so what the interleave costs each
    ///     form is separable.
    ///
    /// The expert traffic is a READ of 35.8 MB -- the published slot's
    /// 4,478,976 bytes times the eight a visit -- through the shipped
    /// wide-grid projection, over a 2 GB buffer cycled by offset so
    /// consecutive visits meet different pages. The bytes and the eviction are
    /// what a cache-state probe needs; a zeroed weight's arithmetic is not part
    /// of the question.
    ///
    /// Opt-in on `/tmp/dynamoe_inkling2_prefill_slots` (~1-3 min at `-O`).
    func testWhatTheSlotFormIsWorthAtARealPrefillsCacheState() throws {
        let marker = "/tmp/dynamoe_inkling2_prefill_slots"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("opt-in: touch \(marker) (the slot form at a visit's cache state)")
        }
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let deviceWeights = try Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let forward = try Inkling2CPUForward(
            config: config, weights: source,
            options: Inkling2ForwardOptions(maxPositions: 8, kvStorage: .float32)
        )
        let executor = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: deviceWeights, host: forward
        )
        executor.gemvFormOverride = nil
        let store = try Inkling2QuantizedProjections.build(
            device: device, queue: queue, library: library,
            weights: deviceWeights, config: config
        )
        executor.quantizedProjections = store
        defer { executor.quantizedProjections = nil }
        print(
            "\u{1F50E} [inkling2 slots] store: \(store.bytes / 1_048_576) MB in "
                + String(format: "%.0f", store.seconds * 1_000) + " ms"
        )

        struct Shape {
            let role: Inkling2TensorRole
            let rows: Int
            let columns: Int
        }
        // The six the walk dispatches a visit, at the published widths.
        let shapes = [
            Shape(role: .attnWqDu, rows: 3_072, columns: 2_304),
            Shape(role: .attnWkDv, rows: 1_024, columns: 2_304),
            Shape(role: .attnWvDv, rows: 1_024, columns: 2_304),
            Shape(role: .attnGate, rows: 3_072, columns: 2_304),
            Shape(role: .attnWoUd, rows: 2_304, columns: 3_072),
            Shape(role: .routerWeight, rows: 128, columns: 2_304),
        ]
        let slots = 8
        let visits = 48
        let stride = MemoryLayout<Float>.stride
        var plan: [(
            role: Inkling2TensorRole, rows: Int, columns: Int,
            input: MTLBuffer, output: MTLBuffer
        )] = []
        for shape in shapes {
            // Eight DISTINCT rows, so a form that read slot 0 eight times fails
            // the equality check below rather than passing on a coincidence.
            let input = try buffer(
                device,
                (0..<slots).flatMap { slot in values(shape.columns, seed: 40 + slot) }
            )
            let output = try XCTUnwrap(device.makeBuffer(
                length: slots * shape.rows * stride, options: .storageModeShared
            ))
            plan.append((
                role: shape.role, rows: shape.rows, columns: shape.columns,
                input: input, output: output
            ))
        }

        // One visit's expert bytes: the published slot times the eight a visit.
        let mixtureBytes = 8 * 4_478_976
        let mixtureWindow = 2 * 1_024 * 1_024 * 1_024
        let mixtureWeight = try XCTUnwrap(device.makeBuffer(
            length: mixtureWindow, options: .storageModeShared
        ))
        let mixtureColumns = config.hiddenSize
        let mixtureRows = mixtureBytes / (mixtureColumns * 2)
        let mixtureInput = try buffer(device, values(mixtureColumns, seed: 7))
        let mixtureOutput = try XCTUnwrap(device.makeBuffer(
            length: mixtureRows * stride, options: .storageModeShared
        ))

        enum Arm: String, CaseIterable {
            case walkPressure, slotPressure, walkBare, slotBare
            var slotForm: Bool { self == .slotPressure || self == .slotBare }
            var hasMixture: Bool { self == .walkPressure || self == .slotPressure }
        }

        func encode(
            _ arm: Arm, encoder: MTLComputeCommandEncoder, arena: Inkling2ScalarArena
        ) throws {
            var mixtureCursor = 0
            func expertBytes() throws {
                let offset = (mixtureCursor * mixtureBytes) % (mixtureWindow - mixtureBytes)
                mixtureCursor += 1
                try executor.gemv(
                    encoder: encoder, weight: mixtureWeight, weightOffset: UInt64(offset),
                    input: mixtureInput, inputOffset: 0,
                    output: mixtureOutput, outputOffset: 0,
                    rows: mixtureRows, columns: mixtureColumns,
                    positions: 1, arena: arena
                )
            }
            for _ in 0..<visits {
                if arm.slotForm {
                    for entry in plan {
                        try executor.gemm(
                            encoder: encoder, role: entry.role, layer: 0,
                            input: entry.input, inputOffset: 0,
                            output: entry.output, outputOffset: 0,
                            rows: entry.rows, columns: entry.columns,
                            positions: slots, arena: arena
                        )
                    }
                    if arm.hasMixture {
                        for _ in 0..<slots { try expertBytes() }
                    }
                } else {
                    for position in 0..<slots {
                        for entry in plan {
                            try executor.gemm(
                                encoder: encoder, role: entry.role, layer: 0,
                                input: entry.input, inputOffset: position * entry.columns * stride,
                                output: entry.output, outputOffset: position * entry.rows * stride,
                                rows: entry.rows, columns: entry.columns,
                                positions: 1, arena: arena
                            )
                        }
                        if arm.hasMixture { try expertBytes() }
                    }
                }
            }
        }

        /// One arm, one command buffer, encode and drain inside the clock: a
        /// caller pays both.
        func milliseconds(_ arm: Arm) throws -> Double {
            guard let command = queue.makeCommandBuffer(),
                  let encoder = command.makeComputeCommandEncoder() else {
                throw Inkling2ForwardError.unsupported("no command buffer")
            }
            let arena = executor.scalarArena()
            let began = DispatchTime.now().uptimeNanoseconds
            try encode(arm, encoder: encoder, arena: arena)
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            let ended = DispatchTime.now().uptimeNanoseconds
            if let error = command.error { throw error }
            arena.clear()
            return Double(ended - began) / 1e6
        }

        // The forms must be the same arithmetic before any time is quoted.
        func capture(_ arm: Arm) throws -> [Inkling2TensorRole: [Float]] {
            _ = try milliseconds(arm)
            var captured: [Inkling2TensorRole: [Float]] = [:]
            for entry in plan {
                captured[entry.role] = read(entry.output, slots * entry.rows)
            }
            return captured
        }
        let walked = try capture(.walkBare)
        let slotted = try capture(.slotBare)
        for entry in plan {
            let lhs = try XCTUnwrap(walked[entry.role])
            let rhs = try XCTUnwrap(slotted[entry.role])
            var worst = 0.0
            var scale = 0.0
            for index in lhs.indices {
                worst = Swift.max(worst, Double(abs(lhs[index] - rhs[index])))
                scale = Swift.max(scale, Double(abs(lhs[index])))
            }
            let drift = scale > 0 ? worst / scale : worst
            print(
                "\u{1F50E} [inkling2 slots] " + entry.role.rawValue + " slot drift "
                    + String(format: "%.1e", drift)
            )
            XCTAssertLessThan(
                drift, 1e-4,
                entry.role.rawValue + ": the slot form re-associates a block, so it is the "
                    + "walk's dot product to rounding"
            )
        }

        // Round one is DISCARDED and the arm order is rotated every round: the
        // first window of a process catches the clock, which is the trap slice
        // 62 recorded and slice 64 repeated.
        var samples: [Arm: [Double]] = [:]
        for round in 0..<6 {
            let order: [Arm] = round % 2 == 0
                ? Arm.allCases : Array(Arm.allCases.reversed())
            for arm in order {
                samples[arm, default: []].append(try milliseconds(arm))
            }
        }
        func median(_ arm: Arm) -> Double {
            let measured = Array((samples[arm] ?? []).dropFirst())
            let sorted = measured.sorted()
            return sorted.isEmpty ? 0 : sorted[sorted.count / 2]
        }

        func perPosition(_ milliseconds: Double) -> Double { milliseconds / Double(slots) }
        let walkPressure = median(.walkPressure)
        let slotPressure = median(.slotPressure)
        let walkBare = median(.walkBare)
        let slotBare = median(.slotBare)
        print(
            "\u{1F50E} [inkling2 slots] ms a position (48 visits, 8 positions): "
                + "walk+experts " + String(format: "%.3f", perPosition(walkPressure))
                + " | slot+experts " + String(format: "%.3f", perPosition(slotPressure))
                + " | walk bare " + String(format: "%.3f", perPosition(walkBare))
                + " | slot bare " + String(format: "%.3f", perPosition(slotBare))
        )
        let saving = perPosition(walkPressure) - perPosition(slotPressure)
        print(
            "\u{1F50E} [inkling2 slots] at a real visit's cache state the slot form is "
                + String(format: "%.2fx", walkPressure / Swift.max(1e-6, slotPressure))
                + ", " + String(format: "%.3f", saving) + " ms a position ("
                + String(format: "%.1f", 100 * saving / 23.5) + "% of a 23.5 ms prefill "
                + "position); bare it is "
                + String(format: "%.2fx", walkBare / Swift.max(1e-6, slotBare))
                + ", and the interleave costs the walk "
                + String(format: "%.3f", perPosition(walkPressure - walkBare))
                + " ms against the slot's "
                + String(format: "%.3f", perPosition(slotPressure - slotBare))
        )
        XCTAssertGreaterThan(walkPressure, 0)
        XCTAssertTrue(store.bytes > 0)
    }

    // MARK: The KV ring a device visit appends into

    /// Slice 44: a visit's FP32 rows are read where the host appended them.
    ///
    /// The kernel's only change is an index -- `(ringSlot + row) % ringSlots`
    /// instead of `row` -- and that is exactly the kind of change that fails
    /// quietly: one slot off reads a neighbouring row's floats, which is a
    /// plausible number and a wrong answer. So the SAME rows are built twice,
    /// once chronologically and once written into a wrapped ring at their
    /// slots, and the two arms must agree to the bit at the published geometry.
    ///
    /// The second half drives `Inkling2VisitState` through a Metal ring factory
    /// and walks it past its window, so what the kernel maps is the ring the
    /// append-and-drop bookkeeping actually produced. It also prints what the
    /// copy this replaces costs: the walk's own profile billed it at 0.11 ms of
    /// a 1.71 ms visit (slice 43), and it is 8.4 MB a visit at this width.
    func testTheAttentionReadsTheRingTheHostAppendedInto() throws {
        let (device, library, queue) = try environment()
        let heads = 24, kvHeads = 8, headDim = 128
        let groups = heads / kvHeads
        let kvWidth = kvHeads * headDim
        let dRel = 16, extent = 1_024
        let splitPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_f32"))))
        let combinePipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_attention_split_combine_f32"))))
        let query = try buffer(device, values(heads * headDim, seed: 41))
        let relative = try buffer(device, values(heads * dRel, seed: 42))
        let bank = try buffer(device, values(dRel * extent, seed: 43))
        let sink = try buffer(device, values(heads, seed: 44))

        func scalars(_ values: [UInt32]) throws -> [MTLBuffer] {
            try values.map { try buffer(device, [$0]) }
        }

        /// One pass of the shipped split pair over `rows` rows, with the ring
        /// arguments given. `ringSlots == 0` is the staged (chronological) arm.
        func attend(
            keys: MTLBuffer, vals: MTLBuffer, rows: Int, position: Int,
            ringSlot: UInt32, ringSlots: UInt32
        ) throws -> [Float] {
            let plan = Inkling2AttentionSplit.plan(rowCount: rows)
            let partials = try buffer(
                device, [Float](repeating: 0, count: plan.splits * heads * (headDim + 2)))
            let output = try buffer(device, [Float](repeating: 0, count: heads * headDim))
            let dump = try buffer(device, [Float](repeating: 0, count: rows))
            var flag = false
            let dumps = try XCTUnwrap(device.makeBuffer(
                bytes: &flag, length: MemoryLayout<Bool>.stride, options: .storageModeShared))
            let constants = try scalars([
                UInt32(heads), UInt32(groups), UInt32(headDim), UInt32(kvWidth), UInt32(rows),
                UInt32(0), UInt32(position), UInt32(dRel), UInt32(extent),
                UInt32(plan.chunk), UInt32(plan.splits)
            ])
            let ringConstants = try scalars([ringSlot, ringSlots])
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            encoder.setComputePipelineState(splitPipeline)
            encoder.setThreadgroupMemoryLength(
                (32 + plan.chunk) * MemoryLayout<Float>.stride, index: 0)
            encoder.setBuffer(query, offset: 0, index: 0)
            encoder.setBuffer(keys, offset: 0, index: 1)
            encoder.setBuffer(vals, offset: 0, index: 2)
            encoder.setBuffer(relative, offset: 0, index: 3)
            encoder.setBuffer(bank, offset: 0, index: 4)
            encoder.setBuffer(sink, offset: 0, index: 5)
            encoder.setBuffer(partials, offset: 0, index: 6)
            for (index, constant) in constants.enumerated() {
                encoder.setBuffer(constant, offset: 0, index: 7 + index)
            }
            encoder.setBuffer(dump, offset: 0, index: 18)
            encoder.setBuffer(dumps, offset: 0, index: 19)
            for (index, constant) in ringConstants.enumerated() {
                encoder.setBuffer(constant, offset: 0, index: 20 + index)
            }
            encoder.dispatchThreadgroups(
                MTLSize(width: heads * plan.splits, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
            encoder.endEncoding()
            let combiner = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            combiner.setComputePipelineState(combinePipeline)
            combiner.setBuffer(partials, offset: 0, index: 0)
            combiner.setBuffer(output, offset: 0, index: 1)
            for (index, constant) in try scalars([UInt32(heads), UInt32(headDim), UInt32(plan.splits)])
                .enumerated() {
                combiner.setBuffer(constant, offset: 0, index: 2 + index)
            }
            combiner.dispatchThreadgroups(
                MTLSize(width: heads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
            combiner.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            return read(output, heads * headDim)
        }

        func difference(_ actual: [Float], _ expected: [Float]) -> Float {
            guard actual.count == expected.count else { return .infinity }
            var worst: Float = 0
            for index in actual.indices { worst = max(worst, abs(actual[index] - expected[index])) }
            return worst
        }

        // The window, chronological: what the staging copy handed the kernel
        // before this slice, and the oracle for both ring arms.
        let rows = 1_024
        let chronologicalKeys = values(rows * kvWidth, seed: 45)
        let chronologicalValues = values(rows * kvWidth, seed: 46)
        let flat = try attend(
            keys: try buffer(device, chronologicalKeys), vals: try buffer(device, chronologicalValues),
            rows: rows, position: rows - 1, ringSlot: 0, ringSlots: 0
        )
        XCTAssertTrue(flat.allSatisfy(\.isFinite), "the staged arm must be finite")

        // The SAME rows in a wrapped ring: a 1,024-slot ring whose oldest row
        // sits at slot 300, so 724 rows are above the head and 300 below it.
        // A mapping off by one wraps in the wrong place and reads its
        // neighbour, which this catches exactly rather than approximately.
        let head = 300
        var wrappedKeys = [Float](repeating: 0, count: rows * kvWidth)
        var wrappedValues = [Float](repeating: 0, count: rows * kvWidth)
        for row in 0..<rows {
            let slot = (head + row) % rows
            wrappedKeys.replaceSubrange(
                (slot * kvWidth)..<((slot + 1) * kvWidth),
                with: chronologicalKeys[(row * kvWidth)..<((row + 1) * kvWidth)]
            )
            wrappedValues.replaceSubrange(
                (slot * kvWidth)..<((slot + 1) * kvWidth),
                with: chronologicalValues[(row * kvWidth)..<((row + 1) * kvWidth)]
            )
        }
        let ringKeys = try buffer(device, wrappedKeys)
        let ringValues = try buffer(device, wrappedValues)
        let byRing = try attend(
            keys: ringKeys, vals: ringValues, rows: rows, position: rows - 1,
            ringSlot: UInt32(head), ringSlots: UInt32(rows)
        )
        XCTAssertEqual(
            difference(byRing, flat), 0,
            "a wrapped ring addressed by slot must read exactly the rows the copy held"
        )
        // And the mapping is load-bearing: the same buffer read as if it were
        // chronological must NOT agree, or this case would pass with the slots
        // ignored.
        let misread = try attend(
            keys: ringKeys, vals: ringValues, rows: rows, position: rows - 1,
            ringSlot: 0, ringSlots: 0
        )
        XCTAssertGreaterThan(
            difference(misread, flat), 1e-2, "the fixture must tell a ring from a copy"
        )

        // The state's own bookkeeping, through a Metal factory: append past the
        // window so the ring wraps, then read it both ways.
        let state = Inkling2VisitState(
            isFullAttention: false, window: rows, stateWidths: [kvWidth], historyDepth: 3
        )
        state.attachRingFactory { capacity, width in
            let bytes = capacity * width * MemoryLayout<Float>.stride
            guard capacity > 0, width > 0, bytes > 0,
                let keys = device.makeBuffer(length: bytes, options: .storageModeShared),
                let values = device.makeBuffer(length: bytes, options: .storageModeShared)
            else { return nil }
            return Inkling2FP32Ring(
                capacity: capacity, width: width,
                keys: keys.contents().bindMemory(to: Float.self, capacity: capacity * width),
                values: values.contents().bindMemory(to: Float.self, capacity: capacity * width),
                owner: Inkling2DeviceRingOwner(keys: keys, values: values)
            )
        }
        let appended = rows + 16
        for index in 0..<appended {
            try state.append(
                key: values(kvWidth, seed: 900 + index), value: values(kvWidth, seed: 1_900 + index)
            )
        }
        XCTAssertEqual(state.rowCount, rows, "the window must hold exactly its rows")
        XCTAssertEqual(state.windowStart, appended - rows)
        let ring = try XCTUnwrap(state.fp32Ring, "the factory must own the rows")
        let owner = try XCTUnwrap(ring.owner as? Inkling2DeviceRingOwner)
        XCTAssertGreaterThanOrEqual(ring.capacity, rows)

        var copiedKeys = [Float](repeating: 0, count: rows * kvWidth)
        var copiedValues = [Float](repeating: 0, count: rows * kvWidth)
        let copiedRowCount = copiedKeys.withUnsafeMutableBufferPointer { pointer in
            state.copyKeyRows(into: pointer.baseAddress!)
        }
        copiedValues.withUnsafeMutableBufferPointer { pointer in
            state.copyValueRows(into: pointer.baseAddress!)
        }
        XCTAssertEqual(copiedRowCount, rows)
        let rowAtATime = state.keys.flatMap { $0 }
        XCTAssertEqual(difference(copiedKeys, rowAtATime), 0, "the copy is the ring, in order")

        let position = state.windowStart + rows - 1
        let fromCopy = try attend(
            keys: try buffer(device, copiedKeys), vals: try buffer(device, copiedValues),
            rows: rows, position: position, ringSlot: 0, ringSlots: 0
        )
        let fromRing = try attend(
            keys: owner.keys, vals: owner.values, rows: rows, position: position,
            ringSlot: UInt32(state.ringSlot), ringSlots: UInt32(state.ringSlots)
        )
        XCTAssertEqual(
            difference(fromRing, fromCopy), 0,
            "the visit's own ring must read as its own chronological copy"
        )

        // What the copy costs, for the record: this is what a visit paid before
        // the ring, and it is the number the walk's profile billed at 0.11 ms.
        let scratch = try buffer(device, [Float](repeating: 0, count: rows * kvWidth))
        var best = Double.greatestFiniteMagnitude
        for round in 0..<5 {
            let began = DispatchTime.now().uptimeNanoseconds
            let destination = scratch.contents().bindMemory(to: Float.self, capacity: rows * kvWidth)
            _ = state.copyKeyRows(into: destination)
            _ = state.copyValueRows(into: destination)
            let elapsed = Double(DispatchTime.now().uptimeNanoseconds - began) / 1_000_000
            if round > 0 { best = min(best, elapsed) }
        }
        print(String(
            format: "inkling2 KV ring: %d rows x %d floats x 2 regions = %.2f MB copied out of a "
                + "wrapped ring in %.4f ms (%.1f GB/s); a device visit reads the ring instead",
            rows, kvWidth, Double(rows * kvWidth * 2 * 4) / 1_048_576, best,
            Double(rows * kvWidth * 2 * 4) / 1_048_576 / 1_024 / best * 1_000
        ))
    }

    // MARK: The attention half's one commit

    /// The two projections the attention tail used to compute on the HOST, on
    /// the device and against the host's own rule.
    ///
    /// Slice 45's mechanism is not a faster copy. The tail needed host VALUES
    /// -- `wr_du @ queryInput` scaled per head, L2-clipped and log-scaled, and
    /// `sink_proj @ queryInput` -- so the visit had to stop the queue between
    /// its halves and wait for the front. Both are projections of a host array
    /// the front already staged, and `inkling_l2_clip_scale_f32` is already the
    /// host's scale-then-clip-then-`tau` rule (the query path uses it), so the
    /// arithmetic can ride the front's encoder and the round trip has nothing
    /// left to carry.
    ///
    /// The fixture bends both ways on purpose: head 0 carries the full weights,
    /// so its scaled norm sits far above the threshold and the clip must bind;
    /// head 1's rows are scaled down to a COMPUTED target of 2.0, so its norm
    /// stays under and `min(..., 1)` must leave it alone. A probe where every
    /// head clips cannot see a `min` that never binds, one where none does
    /// cannot see the clip at all, and a hard-coded multiplier drifted out of
    /// the band on the first seed it was tried with. The log scale is armed too
    /// (`position` is past the floor), so the `tau` multiplication is exercised
    /// rather than being a multiply by one.
    ///
    /// Printed: the host path's cost (production `Inkling2Math.linear` and
    /// `l2Clip`, with the per-head loop transcribed from `relativeStates`) and
    /// the MARGINAL device cost -- a real front buffer with and without these
    /// three dispatches -- so the walk's 0.07 ms of host-only state work has a
    /// model-free number beside it. The host figure excludes the `hostMatrix`
    /// lookups, which are cached after the first visit and billed separately;
    /// a commit of the composition's own would be the other case's number.
    func testTheRelativeStatesAndSinkLogitsAreTheHostRuleOnTheDevice() throws {
        let (device, library, queue) = try environment()
        let heads = 24, dRel = 16, hidden = 2_304
        let threshold: Float = 8
        let position = 20_000
        let tau = Inkling2Math.logScale(position: position, alpha: 0.1, floor: 8_192)
        XCTAssertGreaterThan(tau, 1.01, "the fixture must exercise the log scale, not just 1.0")

        func bfloat(_ value: Float) -> UInt16 {
            UInt16(truncatingIfNeeded: value.bitPattern >> 16)
        }
        func decoded(_ bits: UInt16) -> Float {
            Float(bitPattern: UInt32(bits) << 16)
        }

        // The shard's own bytes: BF16 truncated from a float, so the host
        // reference reads exactly what the kernel reads.
        let wrBits0 = values(heads * dRel * hidden, seed: 3).map(bfloat)
        var wrBits = wrBits0
        let sinkBits = values(heads * hidden, seed: 6).map(bfloat)
        let scaleBits = values(heads * dRel, seed: 5).map(bfloat)
        let input = values(hidden, seed: 4)

        var wr = wrBits.map(decoded)
        let sink = sinkBits.map(decoded)
        let rScale = scaleBits.map(decoded)

        // Head 1 is scaled down to a COMPUTED target rather than a guessed
        // factor: its scaled norm must land under the threshold while head 0's
        // stays far above, and a hard-coded multiplier drifts out of that band
        // with a different `values` seed. The projection is linear, so scaling
        // the weights scales that head's outputs by the same factor.
        let unscaled = Inkling2Math.linear(wr, input, rows: heads * dRel)
        var headOneSquares: Float = 0
        for dimension in 0..<dRel {
            let scaled = unscaled[dRel + dimension] * rScale[dRel + dimension]
            headOneSquares += scaled * scaled
        }
        let target: Float = 2
        let factor = target / max(headOneSquares.squareRoot(), 1e-6)
        for dimension in 0..<dRel {
            let row = dRel + dimension
            for column in 0..<hidden {
                wrBits[row * hidden + column] = bfloat(
                    decoded(wrBits[row * hidden + column]) * factor
                )
            }
        }
        wr = wrBits.map(decoded)

        // The host rule, exactly `relativeStates`' body plus `sinkLogits`.
        var reference = Inkling2Math.linear(wr, input, rows: heads * dRel)
        var norms: [Float] = []
        for head in 0..<heads {
            var slice = Array(reference[(head * dRel)..<((head + 1) * dRel)])
            for dimension in 0..<dRel { slice[dimension] *= rScale[head * dRel + dimension] }
            var squares: Float = 0
            for value in slice { squares += value * value }
            norms.append(squares.squareRoot())
            slice = Inkling2Math.l2Clip(slice, threshold: threshold)
            // A full layer multiplies by the log scale; that is what `isFull`
            // armed in `relativeStates`, so the probe arms it too.
            slice = slice.map { $0 * tau }
            for dimension in 0..<dRel { reference[head * dRel + dimension] = slice[dimension] }
        }
        let sinkReference = Inkling2Math.linear(sink, input, rows: heads)
        // Both branches of the `min` must run, or the comparison cannot tell a
        // clamped head from an untouched one.
        XCTAssertTrue(
            norms.contains(where: { $0 > threshold }),
            "no head's norm exceeds \(threshold); the clip never binds"
        )
        XCTAssertTrue(
            norms.contains(where: { $0 < threshold }),
            "every head's norm exceeds \(threshold); the unclipped branch is untested"
        )

        let wrBuffer = try bits(device, wrBits)
        let sinkBuffer = try bits(device, sinkBits)
        let scaleBuffer = try bits(device, scaleBits)
        let inputBuffer = try buffer(device, input)
        let relativeOutput = try XCTUnwrap(
            device.makeBuffer(length: heads * dRel * 4, options: .storageModeShared)
        )
        let sinkOutput = try XCTUnwrap(
            device.makeBuffer(length: heads * 4, options: .storageModeShared)
        )
        let wideGrid = try XCTUnwrap(
            try device.makeComputePipelineState(
                function: XCTUnwrap(library.makeFunction(name: Inkling2MetalForward.GemvForm.wideGrid.kernelName))
            )
        )
        let clipPipeline = try XCTUnwrap(
            try device.makeComputePipelineState(
                function: XCTUnwrap(library.makeFunction(name: "inkling_l2_clip_scale_f32"))
            )
        )

        // One encoder, three dispatches: the shape the front will carry.
        func encode(_ encoder: MTLComputeCommandEncoder, arena: Inkling2ScalarArena) {
            Inkling2MetalForward.encodeProjection(
                encoder, pipeline: wideGrid,
                weight: wrBuffer, weightOffset: 0,
                input: inputBuffer, inputOffset: 0,
                output: relativeOutput, outputOffset: 0,
                rows: heads * dRel, columns: hidden, positions: 1,
                form: .wideGrid, arena: arena
            )
            // The same bindings `Inkling2MetalForward.l2Clip` makes.
            encoder.setComputePipelineState(clipPipeline)
            encoder.setBuffer(relativeOutput, offset: 0, index: 0)
            encoder.setBuffer(scaleBuffer, offset: 0, index: 1)
            arena.bind(UInt64(0), to: encoder, index: 2)
            arena.bind(UInt32(dRel), to: encoder, index: 3)
            arena.bind(threshold, to: encoder, index: 4)
            arena.bind(tau, to: encoder, index: 5)
            encoder.setThreadgroupMemoryLength(32 * MemoryLayout<Float>.stride, index: 0)
            encoder.dispatchThreadgroups(
                MTLSize(width: heads, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            Inkling2MetalForward.encodeProjection(
                encoder, pipeline: wideGrid,
                weight: sinkBuffer, weightOffset: 0,
                input: inputBuffer, inputOffset: 0,
                output: sinkOutput, outputOffset: 0,
                rows: heads, columns: hidden, positions: 1,
                form: .wideGrid, arena: arena
            )
        }

        func runDevice() throws {
            let arena = Inkling2ScalarArena(device: device)
            defer { arena.clear() }
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            encode(encoder, arena: arena)
            encoder.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
        }

        try runDevice()
        let actualRelative = read(relativeOutput, heads * dRel)
        let actualSink = read(sinkOutput, heads)
        var worstRelative = 0.0
        for index in 0..<(heads * dRel) {
            let expected = Double(reference[index])
            worstRelative = max(worstRelative, abs(Double(actualRelative[index]) - expected) / max(abs(expected), 1e-6))
        }
        var worstSink = 0.0
        for index in 0..<heads {
            let expected = Double(sinkReference[index])
            worstSink = max(worstSink, abs(Double(actualSink[index]) - expected) / max(abs(expected), 1e-6))
        }
        // 2,304 products of order 10 in float, then a clip: the device sums in a
        // different order than vDSP does, and `(x*a)*b` against `x*(a*b)` on the
        // `tau` multiply is one ulp more.
        XCTAssertLessThanOrEqual(worstRelative, 1e-5, "relative states")
        XCTAssertLessThanOrEqual(worstSink, 1e-5, "sink logits")

        // The price, both ways. The host arm is the production rule. The device
        // arm is MARGINAL: the front's own query projection alone, then the same
        // buffer plus this composition -- because in production these three
        // dispatches ride a buffer the visit already commits and already waits
        // on, so what they add is three dispatches' work, not a commit of their
        // own (the case below prices a commit). Round one is discarded, and the
        // two arms alternate order per round, because a first-timed arm reads
        // slow for being first.
        let qRows = heads * 128
        var qBits = [UInt16](repeating: 0, count: qRows * hidden)
        let qValues = values(qRows * hidden, seed: 11)
        for index in qBits.indices { qBits[index] = bfloat(qValues[index]) }
        let qBuffer = try bits(device, qBits)
        let qOutput = try XCTUnwrap(
            device.makeBuffer(length: qRows * 4, options: .storageModeShared)
        )

        func runFront(withState: Bool) throws {
            let arena = Inkling2ScalarArena(device: device)
            defer { arena.clear() }
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            Inkling2MetalForward.encodeProjection(
                encoder, pipeline: wideGrid,
                weight: qBuffer, weightOffset: 0,
                input: inputBuffer, inputOffset: 0,
                output: qOutput, outputOffset: 0,
                rows: qRows, columns: hidden, positions: 1,
                form: .wideGrid, arena: arena
            )
            if withState { encode(encoder, arena: arena) }
            encoder.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
        }

        var hostBest = Double.greatestFiniteMagnitude
        var baseBest = Double.greatestFiniteMagnitude
        var composedBest = Double.greatestFiniteMagnitude
        for round in 0..<6 {
            let hostBegan = DispatchTime.now().uptimeNanoseconds
            var relative = Inkling2Math.linear(wr, input, rows: heads * dRel)
            for head in 0..<heads {
                var slice = Array(relative[(head * dRel)..<((head + 1) * dRel)])
                for dimension in 0..<dRel { slice[dimension] *= rScale[head * dRel + dimension] }
                slice = Inkling2Math.l2Clip(slice, threshold: threshold)
                slice = slice.map { $0 * tau }
                for dimension in 0..<dRel { relative[head * dRel + dimension] = slice[dimension] }
            }
            let sinkLogits = Inkling2Math.linear(sink, input, rows: heads)
            let hostElapsed = Double(DispatchTime.now().uptimeNanoseconds - hostBegan) / 1_000_000
            XCTAssertEqual(relative.count, heads * dRel)
            XCTAssertEqual(sinkLogits.count, heads)

            var base = 0.0, composed = 0.0
            for withState in (round % 2 == 0 ? [false, true] : [true, false]) {
                let began = DispatchTime.now().uptimeNanoseconds
                try runFront(withState: withState)
                let elapsed = Double(DispatchTime.now().uptimeNanoseconds - began) / 1_000_000
                if withState { composed = elapsed } else { base = elapsed }
            }
            if round > 0 {
                hostBest = min(hostBest, hostElapsed)
                baseBest = min(baseBest, base)
                composedBest = min(composedBest, composed)
            }
        }
        print(String(
            format: "inkling2 attention state: host %.4f ms | device +%.4f ms per visit "
                + "(worst %.1e / %.1e relative) -> %+.2f ms/position won at 48 visits",
            hostBest, composedBest - baseBest, worstRelative, worstSink,
            (hostBest - (composedBest - baseBest)) * 48
        ))
    }

    /// What the commit between a visit's attention halves costs.
    ///
    /// One trivial projection, encoded two ways: two command buffers with a
    /// commit and a wait each (the visit's shape before slice 45), or one
    /// command buffer holding a compute encoder, the two 4 KB copies the ring
    /// append became, and a second compute encoder. The dispatches, the bytes
    /// and the arithmetic are identical, so the difference IS the second
    /// boundary: a commit and its wait against a blit in the same buffer.
    ///
    /// A PRICE, not a bound. The two arms are both a few hundred microseconds
    /// of an otherwise idle queue, and one run out of six read the fold arm
    /// slower by as much as the other five read it faster -- the visiting arm's
    /// state is a larger effect than the boundary is. What this case is
    /// authoritative for is the SHAPE: a pickup is on the order of a tenth of a
    /// millisecond, so removing one is worth several milliseconds a position,
    /// and the in-place three-arm walk is what measures the actual win.
    ///
    /// Both arms must land on the same accumulator. The arithmetic is
    /// deterministic and each step reads what the previous one wrote, so an
    /// ordering that a fold broke shows up as a wrong value rather than a
    /// suspiciously good time.
    func testWhatASecondCommitCostsBetweenTwoHalves() throws {
        let (device, library, queue) = try environment()
        let width = 2_304
        let pipeline = try XCTUnwrap(
            try device.makeComputePipelineState(
                function: XCTUnwrap(library.makeFunction(name: "inkling_weighted_accumulate_f32"))
            )
        )
        func makeFloatBuffer() throws -> MTLBuffer {
            try XCTUnwrap(device.makeBuffer(length: width * 4, options: .storageModeShared))
        }
        let source = try makeFloatBuffer()
        let front = try makeFloatBuffer()
        let ring = try makeFloatBuffer()
        let output = try makeFloatBuffer()
        let seed = values(width, seed: 9)
        source.contents().bindMemory(to: Float.self, capacity: width)
            .update(from: seed, count: width)
        XCTAssertEqual(source.length, width * 4)

        func encodeAccumulate(
            _ encoder: MTLComputeCommandEncoder, into destination: MTLBuffer, from input: MTLBuffer
        ) {
            var weight: Float = 1
            var count = UInt32(width)
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(destination, offset: 0, index: 0)
            encoder.setBuffer(input, offset: 0, index: 1)
            encoder.setBytes(&weight, length: MemoryLayout<Float>.stride, index: 2)
            encoder.setBytes(&count, length: MemoryLayout<UInt32>.stride, index: 3)
            encoder.dispatchThreads(
                MTLSize(width: width, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
        }

        func reset(_ buffer: MTLBuffer) {
            buffer.contents().bindMemory(to: Float.self, capacity: width)
                .update(repeating: 0, count: width)
        }

        enum Arm: String, CaseIterable {
            case twoCommits
            case oneCommit
        }

        /// Front dispatch, the append's bytes, tail dispatch. The two arms make
        /// the SAME three moves; only the commit boundaries differ.
        func run(_ arm: Arm) throws -> Double {
            reset(front)
            reset(ring)
            reset(output)
            let began = DispatchTime.now().uptimeNanoseconds
            switch arm {
            case .twoCommits:
                let first = try XCTUnwrap(queue.makeCommandBuffer())
                let firstEncoder = try XCTUnwrap(first.makeComputeCommandEncoder())
                encodeAccumulate(firstEncoder, into: front, from: source)
                firstEncoder.endEncoding()
                first.commit()
                first.waitUntilCompleted()
                if let error = first.error { throw error }
                // The append, as the pre-slice-45 path makes it: a host copy of
                // the row the tail needs.
                ring.contents().bindMemory(to: Float.self, capacity: width)
                    .update(from: front.contents().bindMemory(to: Float.self, capacity: width), count: width)
                let second = try XCTUnwrap(queue.makeCommandBuffer())
                let secondEncoder = try XCTUnwrap(second.makeComputeCommandEncoder())
                encodeAccumulate(secondEncoder, into: output, from: ring)
                secondEncoder.endEncoding()
                second.commit()
                second.waitUntilCompleted()
                if let error = second.error { throw error }
            case .oneCommit:
                let buffer = try XCTUnwrap(queue.makeCommandBuffer())
                let firstEncoder = try XCTUnwrap(buffer.makeComputeCommandEncoder())
                encodeAccumulate(firstEncoder, into: front, from: source)
                firstEncoder.endEncoding()
                let blit = try XCTUnwrap(buffer.makeBlitCommandEncoder())
                blit.copy(
                    from: front, sourceOffset: 0, to: ring, destinationOffset: 0,
                    size: width * 4
                )
                blit.endEncoding()
                let secondEncoder = try XCTUnwrap(buffer.makeComputeCommandEncoder())
                encodeAccumulate(secondEncoder, into: output, from: ring)
                secondEncoder.endEncoding()
                buffer.commit()
                buffer.waitUntilCompleted()
                if let error = buffer.error { throw error }
            }
            // The ordering claim, per arm rather than at the end: the tail
            // dispatch read what the front one wrote through the append's
            // bytes, so a fold that let them overlap would land here.
            let produced = read(output, width)
            for index in 0..<width {
                XCTAssertEqual(produced[index], seed[index], "\(arm.rawValue) reordered the dispatches")
            }
            return Double(DispatchTime.now().uptimeNanoseconds - began) / 1_000_000
        }

        var totals: [Arm: [Double]] = [:]
        for round in 0..<5 {
            for arm in (round % 2 == 0 ? Arm.allCases : Arm.allCases.reversed()) {
                totals[arm, default: []].append(try run(arm))
            }
        }
        let two = totals[.twoCommits]!.dropFirst().min()!
        let one = totals[.oneCommit]!.dropFirst().min()!
        print(String(
            format: "inkling2 attention fold: two commits %.4f ms | one %.4f ms per visit "
                + "(%+.2f ms/position at 48 visits, %.3f ms of the saving is the second commit)",
            two, one, (one - two) * 48, two - one
        ))
    }

    // MARK: Experts

    /// The block-scaled expert row against `Inkling2PackedExpertMatrix.project`,
    /// the host rule the mixture uses, for BOTH layouts.
    ///
    /// The NVFP4 case is the one that matters: nothing on the device reads that
    /// packing yet, and its quirks (two values per byte, low nibble first, 16
    /// blocks, an outer amax scale, and -- until slice 66 -- a BF16 rounding of
    /// each product) are each a way to be quietly wrong. The column count is
    /// odd-block aware (a partial last block) and the row stride is wider than
    /// the logical row, so a stride bug cannot hide.
    ///
    /// `roundsToBF16` selects the RULE, because the library now holds both: the
    /// three production forms hold the dequantized weight at FP32 (the
    /// reference's arithmetic) and the pre-slice-66 forms round it. Comparing a
    /// kernel against the other arithmetic is the failure this parameter exists
    /// to make impossible.
    func testTheExpertRowMatchesTheHostRule() throws {
        let (device, _, _) = try environment()

        /// One kernel, one layout, one alignment. Every pair is run, because the
        /// two fixtures are two different code paths through the block kernel:
        /// an 8-byte-aligned row takes the packed loads, an unaligned one the
        /// byte loop (a shard's tensor offset is not buffer-aligned, so both are
        /// production), and the odd stride is the one that catches a stride bug.
        func check(
            _ name: String, _ layout: Inkling2ExpertQuantLayout, aligned: Bool,
            roundsToBF16: Bool,
            rows: Int = 2, rowsPerGroup: Int = 1
        ) throws {
            let logicalColumns = 40
            let blockSize = layout.blockSize
            let valuesPerByte = layout == .nvfp4 ? 2 : 1
            let packedColumns = (logicalColumns + valuesPerByte - 1) / valuesPerByte
            let weightRowStride = aligned ? ((packedColumns + 7) / 8) * 8 : packedColumns + 3
            let scaleColumns = (logicalColumns + blockSize - 1) / blockSize
            let scaleRowStride = scaleColumns + 1
            let amax: Float = 3.5, denominator: Float = 4.0

            // Bytes whose exponents stay finite, so a decoded value is a number.
            // The bank carries a leading pad the kernel must skip: an expert's
            // rows start partway into a fused tensor, and a kernel that ignored
            // the offset would read the pad as weights and still be plausible.
            let weightPad = aligned ? 8 : 5, scalePad = aligned ? 8 : 3
            var weight = [UInt8](repeating: 0x7F, count: weightPad + rows * weightRowStride)
            for index in 0..<(rows * weightRowStride) {
                weight[weightPad + index] = UInt8(0x21 + (index &* 13) % 0x5C)
            }
            var scales = [UInt8](repeating: 0x7F, count: scalePad + rows * scaleRowStride)
            for index in 0..<(rows * scaleRowStride) {
                // E4M3 near 2^0 for NVFP4; E8M0 (a biased exponent) for MXFP8 --
                // and one byte in five a subnormal/zero block, because a decode
                // that only ever sees a normal exponent never proves it handles
                // the block that has none.
                if index % 5 == 0 {
                    scales[scalePad + index] = layout == .nvfp4 ? UInt8(index % 8) : UInt8(0)
                } else {
                    scales[scalePad + index] = layout == .nvfp4
                        ? UInt8(118 + index % 9) : UInt8(124 + index % 5)
                }
            }
            let input = values(logicalColumns, seed: 31)

            // The host rule reads the SAME slice the kernel does: the pad is
            // addressing, not data.
            let matrix = Inkling2PackedExpertMatrix(
                layout: layout, weight: Array(weight[weightPad...]), weightRowStride: weightRowStride,
                scales: Array(scales[scalePad...]), scaleRowStride: scaleRowStride,
                rows: rows, logicalColumns: logicalColumns,
                expertAmax: amax, outerScaleDenominator: denominator
            )
            let expected = (0..<rows).map {
                roundsToBF16
                    ? matrix.projectRoundedToBF16(row: $0, input: input)
                    : matrix.project(row: $0, input: input)
            }

            let weightBuffer = try XCTUnwrap(device.makeBuffer(
                bytes: weight, length: weight.count, options: .storageModeShared))
            let scaleBuffer = try XCTUnwrap(device.makeBuffer(
                bytes: scales, length: scales.count, options: .storageModeShared))
            let inputBuffer = try buffer(device, input)
            let outputBuffer = try buffer(device, [Float](repeating: 0, count: rows))
            let scalars: [UInt32] = [
                UInt32(logicalColumns), UInt32(weightRowStride), UInt32(scaleRowStride), UInt32(blockSize)
            ]
            let scalarBuffers = try scalars.enumerated().map { index, value in
                try buffer(device, [value])
            }
            let layoutBuffer = try XCTUnwrap(device.makeBuffer(
                bytes: [layout == .nvfp4], length: 1, options: .storageModeShared))
            let outerScale = layout.requiresAmaxDenominator ? amax / denominator : 1
            let outerBuffer = try buffer(device, [outerScale])
            let weightOffsetBuffer = try buffer(device, [UInt64(weightPad)])
            let scaleOffsetBuffer = try buffer(device, [UInt64(scalePad)])
            let rowsBuffer = try buffer(device, [UInt32(rows)])

            try run(
                name, threads: ((rows + rowsPerGroup - 1) / rowsPerGroup, 1, 1),
                threadgroup: (Inkling2ExpertRowDispatch.threadgroup, 1, 1),
                threadgroupMemory: rowsPerGroup > 1 ? 0 : 32 * MemoryLayout<Float>.stride,
                byThreadgroup: true
            ) { encoder in
                encoder.setBuffer(weightBuffer, offset: 0, index: 0)
                encoder.setBuffer(scaleBuffer, offset: 0, index: 1)
                encoder.setBuffer(inputBuffer, offset: 0, index: 2)
                encoder.setBuffer(outputBuffer, offset: 0, index: 3)
                for (index, b) in scalarBuffers.enumerated() { encoder.setBuffer(b, offset: 0, index: 4 + index) }
                encoder.setBuffer(layoutBuffer, offset: 0, index: 8)
                encoder.setBuffer(outerBuffer, offset: 0, index: 9)
                encoder.setBuffer(weightOffsetBuffer, offset: 0, index: 10)
                encoder.setBuffer(scaleOffsetBuffer, offset: 0, index: 11)
                encoder.setBuffer(rowsBuffer, offset: 0, index: 12)
            }
            let actual = read(outputBuffer, rows)
            for row in 0..<rows {
                XCTAssertEqual(
                    actual[row], expected[row],
                    accuracy: max(1e-4, abs(expected[row]) * 1e-3),
                    "\(name) \(layout) aligned \(aligned) row \(row)"
                )
            }
        }

        // One row per threadgroup from three kernels that differ only in their
        // decodes, then the group kernels at their own widths. Every group case
        // runs at 2 rows as well, which is a PARTIAL group for every width
        // above it, and at 5 rows, which is a full group plus a partial one --
        // the tail is where a group kernel indexes past its row count.
        for (name, rowsPerGroup, roundsToBF16) in [
            // The rounded family: the three legacy row kernels, the width-1 group
            // form that shipped before slice 66, and the wider group widths
            // slice 37 measured and rejected (they keep the rule they were
            // measured under).
            ("inkling_expert_row_f32", 1, true),
            ("inkling_expert_row_bits_f32", 1, true),
            ("inkling_expert_row_block_f32", 1, true),
            (Inkling2ExpertRowDispatch.roundedKernelName, 1, true),
            ("inkling_expert_row_group2_f32", 2, true),
            ("inkling_expert_row_group4_f32", 4, true),
            ("inkling_expert_row_group8_f32", 8, true),
            // And the production form, against the FP32 rule.
            (Inkling2ExpertRowDispatch.kernelName, 1, false)
        ] {
            for layout in [Inkling2ExpertQuantLayout.nvfp4, .mxfp8] {
                for aligned in [true, false] {
                    try check(
                        name, layout, aligned: aligned, roundsToBF16: roundsToBF16,
                        rows: 2, rowsPerGroup: rowsPerGroup
                    )
                }
                if rowsPerGroup > 1 {
                    for aligned in [true, false] {
                        try check(
                            name, layout, aligned: aligned, roundsToBF16: roundsToBF16,
                            rows: 5, rowsPerGroup: rowsPerGroup
                        )
                    }
                }
            }
        }
    }

    /// A resident packed slot projects exactly as the host rule says, for BOTH
    /// regions and BOTH layouts.
    ///
    /// This is the binding the arena needs before it can be wired into the
    /// mixture: a slot is ONE buffer holding four regions at the geometry's own
    /// offsets, and the kernel addresses each region from the slot's base. The
    /// fixture is built so a plausible bug fails: the two regions have
    /// DIFFERENT row strides (as the real banks do), the slot has a leading pad
    /// and a second slot behind it, and the bytes are wide-ranging -- so a
    /// kernel that read the down region with the gate/up stride, or that ignored
    /// the slot's base offset, or that read slot 0 when asked for slot 1, is a
    /// wrong value rather than a plausible one.
    func testAResidentSlotProjectsAsTheHostRuleSays() throws {
        let (device, library, queue) = try environment()
        // The legacy row kernel and the group-1 body the mixture dispatches, and
        // since slice 66 they are two ARITHMETICS as well as two bodies: the row
        // kernel keeps the per-value BF16 round the library still builds, and the
        // group-1 body holds the dequantized value at FP32. The slot binding has
        // to be right in both, so each pipeline is checked against its own rule.
        let pipelines: [(MTLComputePipelineState, Bool)] = try [
            ("inkling_expert_row_f32", true), (Inkling2ExpertRowDispatch.kernelName, false)
        ].map { name, roundsToBF16 in
            (try XCTUnwrap(try device.makeComputePipelineState(
                function: XCTUnwrap(library.makeFunction(name: name))
            )), roundsToBF16)
        }
        for (pipeline, roundsToBF16) in pipelines {
        for layout in [Inkling2ExpertQuantLayout.nvfp4, .mxfp8] {
            let valuesPerByte = layout.valuesPerByte
            // Gate/up: 4 rows of 40 logical columns; down: 3 rows of 24, so the
            // two regions cannot share a stride by accident.
            let gateUpRows = 4, gateUpColumns = 40
            let downRows = 3, downColumns = 24
            let gateUpPacked = gateUpColumns / valuesPerByte + 2
            let downPacked = downColumns / valuesPerByte + 1
            let gateUpScaleStride = gateUpColumns / layout.blockSize + 1
            let downScaleStride = downColumns / layout.blockSize + 1
            let geometry = try XCTUnwrap(Inkling2ExpertSlotGeometry.make(
                gateUpRows: gateUpRows, gateUpRowStride: gateUpPacked,
                gateUpScaleRowStride: gateUpScaleStride,
                downRows: downRows, downRowStride: downPacked,
                downScaleRowStride: downScaleStride
            ))
            let address = geometry.slotAddress
            XCTAssertEqual(address.gateUpWeightRowStride, gateUpPacked)
            XCTAssertEqual(address.downWeightRowStride, downPacked)
            XCTAssertEqual(address.gateUpRows, gateUpRows)
            XCTAssertEqual(address.downRows, downRows)

            // Two slots. The scale regions hold small exponents (E4M3 near 2^0
            // for NVFP4, E8M0 near 2^1 for MXFP8) so no row cancels to noise,
            // and the weight regions are wide-ranging patterns -- each slot's
            // own, so a base-offset bug reads the neighbour's bytes.
            let slots = 2
            var slotBytes = [UInt8](repeating: 0, count: slots * geometry.slotBytes)
            for slot in 0..<slots {
                let base = slot * geometry.slotBytes
                func isScale(_ index: Int) -> Bool {
                    (index >= geometry.gateUpScaleOffset && index < geometry.downWeightOffset)
                        || index >= geometry.downScaleOffset
                }
                for index in 0..<geometry.slotBytes {
                    if isScale(index) {
                        slotBytes[base + index] = layout == .nvfp4
                            ? UInt8(122 + (index &+ slot) % 5)   // E4M3 around 1.0
                            : UInt8(126 + (index &+ slot) % 3)   // E8M0 around 2^-1..2^1
                    } else {
                        slotBytes[base + index] = UInt8(0x01 + (index &* 7 &+ slot &* 53) % 0x7E)
                    }
                }
            }
            let slotBuffer = try XCTUnwrap(device.makeBuffer(
                bytes: slotBytes, length: slotBytes.count, options: .storageModeShared
            ))
            let arena = Inkling2ScalarArena(device: device)
            defer { arena.clear() }

            for (isGateUp, rows, columns, weightOffset, scaleOffset, weightStride, scaleStride) in [
                (true, gateUpRows, gateUpColumns, address.gateUpWeight, address.gateUpScale,
                 address.gateUpWeightRowStride, address.gateUpScaleRowStride),
                (false, downRows, downColumns, address.downWeight, address.downScale,
                 address.downWeightRowStride, address.downScaleRowStride)
            ] {
                let input = values(columns, seed: isGateUp ? 11 : 13)
                let inputBuffer = try buffer(device, input)
                let outputBuffer = try XCTUnwrap(device.makeBuffer(
                    length: rows * MemoryLayout<Float>.stride, options: .storageModeShared
                ))
                let amax: Float = 3.5, denominator: Float = 4
                let outerScale = layout.requiresAmaxDenominator ? amax / denominator : 1
                let slotIndex = 1
                let base = slotIndex * geometry.slotBytes
                let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                Inkling2SlotProjection.encode(
                    pipeline: pipeline, encoder: encoder,
                    slot: slotBuffer, slotBaseOffset: base,
                    address: address, isGateUp: isGateUp,
                    input: inputBuffer, output: outputBuffer,
                    rows: rows, logicalColumns: columns,
                    layout: layout, outerScale: outerScale, arena: arena
                )
                encoder.endEncoding()
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                if let error = commandBuffer.error { throw error }

                // The host rule reads the SAME bytes the kernel did: the slot's
                // region at its own offset, row by row, with that region's
                // stride.
                let raw = slotBytes
                func byte(_ index: Int) -> UInt8 { raw[base + index] }
                let matrix = Inkling2PackedExpertMatrix(
                    layout: layout,
                    weight: (0..<(rows * weightStride)).map { byte(weightOffset + $0) },
                    weightRowStride: weightStride,
                    scales: (0..<(rows * scaleStride)).map { byte(scaleOffset + $0) },
                    scaleRowStride: scaleStride,
                    rows: rows, logicalColumns: columns,
                    expertAmax: amax, outerScaleDenominator: denominator
                )
                let actual = read(outputBuffer, rows)
                for row in 0..<rows {
                    let expected = roundsToBF16
                        ? matrix.projectRoundedToBF16(row: row, input: input)
                        : matrix.project(row: row, input: input)
                    XCTAssertEqual(
                        actual[row], expected,
                        accuracy: max(1e-4, abs(expected) * 1e-3),
                        "\(layout) \(isGateUp ? "gate/up" : "down") row \(row)"
                    )
                }
            }
        }
        }
    }

    /// The PLAN form of the expert row against the constant form, on the same
    /// bytes (slice 48).
    ///
    /// This is the claim the fold rests on: a dispatch that reads its slot and its
    /// outer scale from a route plan computes what the host-addressed dispatch
    /// computes, because they are one body. The fixture gives the plan entry slot
    /// 1 and the constant form slot 1's base, so a plan that ignored its entry
    /// would land on slot 0's bytes -- and the two bytes differ in every region.
    /// Bit equality is required: the same lane map, the same sums, the same
    /// arithmetic.
    func testThePlannedSlotProjectionIsTheHostAddressedForm() throws {
        let (device, library, queue) = try environment()
        let constant = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: Inkling2ExpertRowDispatch.kernelName))
        ))
        let planned = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: Inkling2ExpertRowDispatch.planKernelName))
        ))
        for layout in [Inkling2ExpertQuantLayout.nvfp4, .mxfp8] {
            let valuesPerByte = layout.valuesPerByte
            let gateUpRows = 4, gateUpColumns = 40
            let downRows = 3, downColumns = 24
            let gateUpPacked = gateUpColumns / valuesPerByte + 2
            let downPacked = downColumns / valuesPerByte + 1
            let gateUpScaleStride = gateUpColumns / layout.blockSize + 1
            let downScaleStride = downColumns / layout.blockSize + 1
            let geometry = try XCTUnwrap(Inkling2ExpertSlotGeometry.make(
                gateUpRows: gateUpRows, gateUpRowStride: gateUpPacked,
                gateUpScaleRowStride: gateUpScaleStride,
                downRows: downRows, downRowStride: downPacked,
                downScaleRowStride: downScaleStride
            ))
            let address = geometry.slotAddress
            let slots = 3
            var slotBytes = [UInt8](repeating: 0, count: slots * geometry.slotBytes)
            for slot in 0..<slots {
                let base = slot * geometry.slotBytes
                func isScale(_ index: Int) -> Bool {
                    (index >= geometry.gateUpScaleOffset && index < geometry.downWeightOffset)
                        || index >= geometry.downScaleOffset
                }
                for index in 0..<geometry.slotBytes {
                    if isScale(index) {
                        slotBytes[base + index] = layout == .nvfp4
                            ? UInt8(122 + (index &+ slot) % 5)
                            : UInt8(126 + (index &+ slot) % 3)
                    } else {
                        slotBytes[base + index] = UInt8(0x01 + (index &* 7 &+ slot &* 53) % 0x7E)
                    }
                }
            }
            let slotBuffer = try XCTUnwrap(device.makeBuffer(
                bytes: slotBytes, length: slotBytes.count, options: .storageModeShared
            ))
            let arena = Inkling2ScalarArena(device: device)
            defer { arena.clear() }

            let slotIndex = 1
            let amax: Float = 3.5, denominator: Float = 4
            let outerScale = layout.requiresAmaxDenominator ? amax / denominator : 1
            let table = try XCTUnwrap(device.makeBuffer(
                length: MemoryLayout<Inkling2RouteEntry>.stride, options: .storageModeShared
            ))
            table.contents().bindMemory(to: Inkling2RouteEntry.self, capacity: 1)[0] =
                Inkling2RouteEntry(slot: UInt32(slotIndex), outerGateUp: outerScale,
                                   outerDown: outerScale, weight: 0.75)

            for (isGateUp, rows, columns) in [
                (true, gateUpRows, gateUpColumns), (false, downRows, downColumns)
            ] {
                let inputBuffer = try buffer(device, values(columns, seed: isGateUp ? 11 : 13))
                let constantOut = try XCTUnwrap(device.makeBuffer(
                    length: rows * MemoryLayout<Float>.stride, options: .storageModeShared
                ))
                let plannedOut = try XCTUnwrap(device.makeBuffer(
                    length: rows * MemoryLayout<Float>.stride, options: .storageModeShared
                ))
                // One command buffer, two dispatches: the same input, the same
                // slot, two argument lists.
                let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                Inkling2SlotProjection.encode(
                    pipeline: constant, encoder: encoder,
                    slot: slotBuffer, slotBaseOffset: slotIndex * geometry.slotBytes,
                    address: address, isGateUp: isGateUp,
                    input: inputBuffer, output: constantOut,
                    rows: rows, logicalColumns: columns,
                    layout: layout, outerScale: outerScale, arena: arena
                )
                Inkling2SlotProjection.encodePlanned(
                    pipeline: planned, encoder: encoder,
                    slot: slotBuffer, plan: table, planIndex: 0,
                    slotStride: geometry.slotBytes,
                    address: address, isGateUp: isGateUp,
                    input: inputBuffer, output: plannedOut,
                    rows: rows, logicalColumns: columns,
                    layout: layout, arena: arena
                )
                encoder.endEncoding()
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                if let error = commandBuffer.error { throw error }

                let expected = read(constantOut, rows)
                let actual = read(plannedOut, rows)
                for row in 0..<rows {
                    XCTAssertEqual(
                        actual[row], expected[row], accuracy: 0,
                        "\(layout) \(isGateUp ? "gate/up" : "down") row \(row) moved"
                    )
                }
                XCTAssertTrue(
                    expected.contains { abs($0) > 1e-3 },
                    "the fixture projected zeros, so equality would prove nothing"
                )
            }
        }
    }

    /// The plan gather: every entry comes from the table's row for the router's
    /// index, with the ROUTE's weight rather than the table's.
    ///
    /// Model-free, and it is the only place the gather can be wrong in a way the
    /// expert kernels would not notice: a plan that kept the table's weight would
    /// fold every expert in with whatever that row's default was.
    func testTheRoutePlanGathersItsLayerTableByTheRouterIndices() throws {
        let (device, library, queue) = try environment()
        let pipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_route_plan_f32"))
        ))
        let arena = Inkling2ScalarArena(device: device)
        defer { arena.clear() }

        let experts = 6, topK = 4
        let table = (0..<experts).map { expert in
            Inkling2RouteEntry(
                slot: UInt32(400 + expert),
                outerGateUp: Float(expert) + 0.25,
                outerDown: Float(expert) + 0.5
            )
        }
        let tableBuffer = device.makeBuffer(
            length: experts * MemoryLayout<Inkling2RouteEntry>.stride, options: .storageModeShared
        )
        let tableRaw = try XCTUnwrap(tableBuffer)
        tableRaw.contents().bindMemory(to: Inkling2RouteEntry.self, capacity: experts)
            .update(from: table, count: experts)
        // Deliberately out of order and non-monotone, with one repeat.
        let indices: [UInt32] = [4, 0, 5, 4]
        let weights: [Float] = [0.5, 0.125, -0.25, 0.0625]
        let plan = try XCTUnwrap(device.makeBuffer(
            length: topK * MemoryLayout<Inkling2RouteEntry>.stride, options: .storageModeShared
        ))
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(try buffer(device, indices), offset: 0, index: 0)
        encoder.setBuffer(try buffer(device, weights), offset: 0, index: 1)
        encoder.setBuffer(tableRaw, offset: 0, index: 2)
        arena.bind(UInt32(topK), to: encoder, index: 3)
        encoder.setBuffer(plan, offset: 0, index: 4)
        encoder.dispatchThreads(
            MTLSize(width: topK, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
        encoder.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if let error = commandBuffer.error { throw error }

        let gathered = Array(UnsafeBufferPointer(
            start: plan.contents().bindMemory(to: Inkling2RouteEntry.self, capacity: topK),
            count: topK
        ))
        for route in 0..<topK {
            let source = table[Int(indices[route])]
            XCTAssertEqual(gathered[route].slot, source.slot, "route \(route) slot")
            XCTAssertEqual(gathered[route].outerGateUp, source.outerGateUp, "route \(route) up")
            XCTAssertEqual(gathered[route].outerDown, source.outerDown, "route \(route) down")
            XCTAssertEqual(gathered[route].weight, weights[route], "route \(route) weight")
        }
        XCTAssertEqual(MemoryLayout<Inkling2RouteEntry>.stride, 16)
    }

    /// The planned fold is the constant fold, with the weight read from the
    /// entry: bit-identical, because both kernels run `a += w * b`.
    func testThePlannedAccumulateFoldsWithTheRoutesWeight() throws {
        let (device, library, queue) = try environment()
        let constant = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_weighted_accumulate_f32"))
        ))
        let planned = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_weighted_accumulate_plan_f32"))
        ))
        let arena = Inkling2ScalarArena(device: device)
        defer { arena.clear() }
        let width = 96
        let seed = values(width, seed: 21)
        let sourceValues = values(width, seed: 22)
        let source = try buffer(device, sourceValues)
        let constantOut = try buffer(device, seed)
        let plannedOut = try buffer(device, seed)
        let weight: Float = 0.375
        let plan = try XCTUnwrap(device.makeBuffer(
            length: MemoryLayout<Inkling2RouteEntry>.stride, options: .storageModeShared
        ))
        plan.contents().bindMemory(to: Inkling2RouteEntry.self, capacity: 1)[0] =
            Inkling2RouteEntry(slot: 0, outerGateUp: 1, outerDown: 1, weight: weight)

        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
        encoder.setComputePipelineState(constant)
        encoder.setBuffer(constantOut, offset: 0, index: 0)
        encoder.setBuffer(source, offset: 0, index: 1)
        arena.bind(weight, to: encoder, index: 2)
        arena.bind(UInt32(width), to: encoder, index: 3)
        encoder.dispatchThreads(
            MTLSize(width: width, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
        encoder.setComputePipelineState(planned)
        encoder.setBuffer(plannedOut, offset: 0, index: 0)
        encoder.setBuffer(source, offset: 0, index: 1)
        arena.bind(UInt32(width), to: encoder, index: 3)
        encoder.setBuffer(plan, offset: 0, index: 4)
        arena.bind(UInt32(0), to: encoder, index: 5)
        encoder.dispatchThreads(
            MTLSize(width: width, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
        encoder.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if let error = commandBuffer.error { throw error }

        let expected = read(constantOut, width)
        let actual = read(plannedOut, width)
        var moved = false
        for index in 0..<width {
            XCTAssertEqual(actual[index], expected[index], accuracy: 0,
                           "element \(index) moved")
            if abs(actual[index] - seed[index]) > 1e-6 { moved = true }
        }
        XCTAssertTrue(moved, "the fold added nothing, so equality would prove nothing")
    }

    /// The PUBLISHED slot shape against the host rule, at the width the mixture
    /// dispatches.
    ///
    /// The small fixtures prove the strides, the padding and the tails; this one
    /// proves the production geometry -- 2,304 gate/up rows over 2,304 columns,
    /// 2,304 down rows over 1,152, a packed row of 1,152 + 144 bytes and 576 +
    /// 72, on a slot whose regions are 8-byte aligned the way the arena's are --
    /// so the packed-load path the mixture actually runs is the path under test.
    /// Every row is written; a sample is compared, the first two and the last
    /// two, which covers the interleave, the last block and the row-count tail.
    func testThePublishedSlotShapeProjectsAsTheHostRuleSays() throws {
        let (device, library, queue) = try environment()
        let pipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: Inkling2ExpertRowDispatch.kernelName))
        ))
        let hidden = 2_304, intermediate = 1_152
        let layout = Inkling2ExpertQuantLayout.nvfp4
        let geometry = try XCTUnwrap(Inkling2ExpertSlotGeometry.make(
            gateUpRows: 2 * intermediate, gateUpRowStride: hidden / 2,
            gateUpScaleRowStride: hidden / 16,
            downRows: hidden, downRowStride: intermediate / 2,
            downScaleRowStride: intermediate / 16
        ))
        XCTAssertEqual(geometry.slotBytes, 4_478_976, "the published slot's four ranges")

        // One slot, filled in place: scale regions hold E4M3 codes near 2^0 (a
        // value is a number, not a NaN) and the weight regions a wide pattern.
        let slotBuffer = try XCTUnwrap(device.makeBuffer(
            length: geometry.slotBytes, options: .storageModeShared
        ))
        let bytes = slotBuffer.contents().bindMemory(to: UInt8.self, capacity: geometry.slotBytes)
        for index in 0..<geometry.slotBytes {
            let isScale = (index >= geometry.gateUpScaleOffset && index < geometry.downWeightOffset)
                || index >= geometry.downScaleOffset
            bytes[index] = isScale ? UInt8(56 + index % 5) : UInt8(1 + (index &* 37) % 0x7E)
        }
        let slot = Array(UnsafeBufferPointer(start: bytes, count: geometry.slotBytes))

        let arena = Inkling2ScalarArena(device: device)
        defer { arena.clear() }
        let address = geometry.slotAddress
        let amax: Float = 3.5, denominator: Float = 4
        for (isGateUp, rows, columns, weightOffset, scaleOffset, weightStride, scaleStride) in [
            (true, 2 * intermediate, hidden, address.gateUpWeight, address.gateUpScale,
             address.gateUpWeightRowStride, address.gateUpScaleRowStride),
            (false, hidden, intermediate, address.downWeight, address.downScale,
             address.downWeightRowStride, address.downScaleRowStride)
        ] {
            let matrix = Inkling2PackedExpertMatrix(
                layout: layout,
                weight: Array(slot[weightOffset..<(weightOffset + rows * weightStride)]),
                weightRowStride: weightStride,
                scales: Array(slot[scaleOffset..<(scaleOffset + rows * scaleStride)]),
                scaleRowStride: scaleStride,
                rows: rows, logicalColumns: columns,
                expertAmax: amax, outerScaleDenominator: denominator
            )
            let input = values(columns, seed: isGateUp ? 71 : 73)
            let inputBuffer = try buffer(device, input)
            let outputBuffer = try XCTUnwrap(device.makeBuffer(
                length: rows * MemoryLayout<Float>.stride, options: .storageModeShared
            ))
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            Inkling2SlotProjection.encode(
                pipeline: pipeline, encoder: encoder,
                slot: slotBuffer, slotBaseOffset: 0,
                address: address, isGateUp: isGateUp,
                input: inputBuffer, output: outputBuffer,
                rows: rows, logicalColumns: columns,
                layout: layout, outerScale: amax / denominator, arena: arena
            )
            encoder.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            let actual = read(outputBuffer, rows)
            for row in [0, 1, rows - 2, rows - 1] {
                let expected = matrix.project(row: row, input: input)
                XCTAssertEqual(
                    actual[row], expected,
                    accuracy: max(1e-4, abs(expected) * 1e-3),
                    "\(isGateUp ? "gate/up" : "down") row \(row) of \(rows)"
                )
            }
        }
    }

    /// A slot filled from a bank file projects exactly as the bank itself does.
    ///
    /// This is the equivalence the mixture's arena path rests on: a resident
    /// slot is a byte copy of the expert's four ranges, so the projection that
    /// reads it must equal the one that reads the fused bank at that expert's
    /// offset. It is checked on a temp file standing in for a shard (the reader
    /// is the same POSIX call either way), so it runs with no checkpoint.
    func testASlotFilledFromABankProjectsAsTheBankDoes() throws {
        let (device, _, queue) = try environment()
        guard let library = device.makeDefaultLibrary() else { throw XCTSkip("no default library") }
        let pipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_expert_row_f32"))
        ))
        let layout = Inkling2ExpertQuantLayout.nvfp4
        let gateUpRows = 4, gateUpColumns = 32
        let downRows = 3, downColumns = 16
        let gateUpPacked = gateUpColumns / 2 + 2
        let downPacked = downColumns / 2 + 1
        let gateUpScaleStride = gateUpColumns / layout.blockSize + 1
        let downScaleStride = downColumns / layout.blockSize + 1
        let geometry = try XCTUnwrap(Inkling2ExpertSlotGeometry.make(
            gateUpRows: gateUpRows, gateUpRowStride: gateUpPacked,
            gateUpScaleRowStride: gateUpScaleStride,
            downRows: downRows, downRowStride: downPacked,
            downScaleRowStride: downScaleStride
        ))
        // A "shard": one expert's four ranges, in the arena's own order, behind
        // a leading pad so nothing is accidentally at offset zero.
        let pad = 16
        var file = [UInt8](repeating: 0xAB, count: pad)
        let gateUpWeight = (0..<geometry.gateUpWeightBytes).map { UInt8(0x11 + $0 % 0x40) }
        let gateUpScale = (0..<geometry.gateUpScaleBytes).map { UInt8(120 + $0 % 6) }
        let downWeight = (0..<geometry.downWeightBytes).map { UInt8(0x31 + $0 % 0x50) }
        let downScale = (0..<geometry.downScaleBytes).map { UInt8(119 + $0 % 7) }
        file += gateUpWeight + gateUpScale + downWeight + downScale
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("inkling2-slot-bank-\(UUID().uuidString).bin")
        try Data(file).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let reader = try Inkling2ArenaShardReader(url: url)
        let gateUpBase = UInt64(pad)
        let gateUpScaleBase = gateUpBase + UInt64(gateUpWeight.count)
        let downBase = gateUpScaleBase + UInt64(gateUpScale.count)
        let downScaleBase = downBase + UInt64(downWeight.count)

        let source = try XCTUnwrap(device.makeBuffer(
            bytes: file, length: file.count, options: .storageModeShared
        ))
        let arena = Inkling2ExpertArena(capacity: 2, geometry: geometry)
        let slotBuffer = try XCTUnwrap(device.makeBuffer(
            length: 2 * geometry.slotBytes, options: .storageModeShared
        ))
        arena.attachSlotBuffer(slotBuffer)
        let slot = try arena.slot(
            layer: 0, expert: 0, reader: reader,
            gateUpSourceOffset: gateUpBase, gateUpScaleSourceOffset: gateUpScaleBase,
            downSourceOffset: downBase, downScaleSourceOffset: downScaleBase
        )
        // The slot must be a byte copy of the bank, not merely something that
        // reads plausibly.
        let slotPointer = slotBuffer.contents().bindMemory(to: UInt8.self, capacity: 2 * geometry.slotBytes)
        let filePointer = source.contents().bindMemory(to: UInt8.self, capacity: file.count)
        for index in 0..<geometry.slotBytes {
            XCTAssertEqual(
                slotPointer[slot * geometry.slotBytes + index], filePointer[pad + index],
                "slot byte \(index)"
            )
        }

        let scalars = Inkling2ScalarArena(device: device)
        defer { scalars.clear() }
        let address = geometry.slotAddress
        for (isGateUp, rows, columns) in [
            (true, gateUpRows, gateUpColumns), (false, downRows, downColumns)
        ] {
            let input = values(columns, seed: isGateUp ? 21 : 23)
            let inputBuffer = try buffer(device, input)
            let fromSlot = try XCTUnwrap(device.makeBuffer(
                length: rows * MemoryLayout<Float>.stride, options: .storageModeShared
            ))
            let fromBank = try XCTUnwrap(device.makeBuffer(
                length: rows * MemoryLayout<Float>.stride, options: .storageModeShared
            ))
            let outerScale: Float = 0.75
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            Inkling2SlotProjection.encode(
                pipeline: pipeline, encoder: encoder,
                slot: slotBuffer, slotBaseOffset: slot * geometry.slotBytes,
                address: address, isGateUp: isGateUp,
                input: inputBuffer, output: fromSlot,
                rows: rows, logicalColumns: columns,
                layout: layout, outerScale: outerScale, arena: scalars
            )
            // The same projection off the bank, addressed directly: the shard
            // buffer, the expert's region offset, the bank's own strides.
            let region = address.projection(isGateUp: isGateUp)
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(source, offset: 0, index: 0)
            encoder.setBuffer(source, offset: 0, index: 1)
            encoder.setBuffer(inputBuffer, offset: 0, index: 2)
            encoder.setBuffer(fromBank, offset: 0, index: 3)
            encoder.setBuffer(scalars.make(UInt32(columns)), offset: 0, index: 4)
            encoder.setBuffer(scalars.make(UInt32(region.weightRowStride)), offset: 0, index: 5)
            encoder.setBuffer(scalars.make(UInt32(region.scaleRowStride)), offset: 0, index: 6)
            encoder.setBuffer(scalars.make(UInt32(layout.blockSize)), offset: 0, index: 7)
            encoder.setBuffer(scalars.make(true), offset: 0, index: 8)
            encoder.setBuffer(scalars.make(outerScale), offset: 0, index: 9)
            encoder.setBuffer(scalars.make(gateUpBase + UInt64(region.weightOffset)), offset: 0, index: 10)
            encoder.setBuffer(scalars.make(gateUpBase + UInt64(region.scaleOffset)), offset: 0, index: 11)
            encoder.setThreadgroupMemoryLength(32 * MemoryLayout<Float>.stride, index: 0)
            encoder.dispatchThreadgroups(
                MTLSize(width: rows, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
            encoder.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            let resident = read(fromSlot, rows)
            let direct = read(fromBank, rows)
            for row in 0..<rows {
                XCTAssertEqual(
                    resident[row], direct[row],
                    accuracy: max(1e-5, abs(direct[row]) * 1e-5),
                    "\(isGateUp ? "gate/up" : "down") row \(row): the slot must be the bank"
                )
            }
        }
    }

    /// A REAL expert bank's slot, filled by `pread` from the checkpoint file,
    /// byte for byte.
    ///
    /// The slot is filled from FILE offsets while the mixture reads SEGMENT
    /// offsets: on a machine whose shard is split to fit `maxBufferLength` the
    /// two differ by the segment's origin, and a slot filled without it holds a
    /// plausible range of the wrong bytes -- no crash, no error, just a wrong
    /// model. That is the failure this pins, so it is checked against the mmap
    /// the mixture uses rather than against itself.
    func testAPublishedBankFillsItsSlotWithTheBanksOwnBytes() throws {
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, _, _) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let origins = InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        let weights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers, fileOrigins: origins
        )
        let layer = 0, expert = 1
        let gateUp = try weights.expertBank(.expertW13, layer: layer, expert: expert)
        let down = try weights.expertBank(.expertW2, layer: layer, expert: expert)
        let geometry = try XCTUnwrap(Inkling2ExpertSlotGeometry.make(
            gateUpRows: 2 * config.moeIntermediateSize,
            gateUpRowStride: gateUp.rowStride,
            gateUpScaleRowStride: gateUp.scaleRowStride,
            downRows: config.hiddenSize,
            downRowStride: down.rowStride,
            downScaleRowStride: down.scaleRowStride
        ))

        // A slot is a copy at FIXED strides, and the published checkpoint mixes
        // layouts: layers 0...19 are NVFP4 (a 1,152-byte packed `w13` row) and
        // the last four are MXFP8 (2,304 bytes). The arena must refuse the
        // latter rather than copy the first half of each row into a slot.
        XCTAssertTrue(geometry.holds(
            weightRowStride: gateUp.rowStride, scaleRowStride: gateUp.scaleRowStride,
            downWeightRowStride: down.rowStride, downScaleRowStride: down.scaleRowStride
        ))
        let lateGateUp = try weights.expertBank(
            .expertW13, layer: config.numHiddenLayers - 1, expert: 0
        )
        let lateDown = try weights.expertBank(
            .expertW2, layer: config.numHiddenLayers - 1, expert: 0
        )
        XCTAssertNotEqual(
            lateGateUp.rowStride, gateUp.rowStride,
            "the published checkpoint is expected to mix quantized layouts between layers"
        )
        XCTAssertFalse(geometry.holds(
            weightRowStride: lateGateUp.rowStride, scaleRowStride: lateGateUp.scaleRowStride,
            downWeightRowStride: lateDown.rowStride, downScaleRowStride: lateDown.scaleRowStride
        ), "an MXFP8 bank must not be copied into an NVFP4 slot")


        // The checkpoint's weights file: the largest safetensors beside the
        // config, and the one the catalog's offsets are relative to.
        let directory = snapshot.resolvingSymlinksInPath()
        let files = try FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: [.fileSizeKey]
        )
        let shardURL = try XCTUnwrap(files.filter { $0.pathExtension == "safetensors" }.max { lhs, rhs in
            let left = (try? lhs.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            let right = (try? rhs.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
            return left < right
        })
        let reader = try Inkling2ArenaShardReader(url: shardURL)

        let arena = Inkling2ExpertArena(capacity: 1, geometry: geometry)
        let slotBuffer = try XCTUnwrap(device.makeBuffer(
            length: geometry.slotBytes, options: .storageModeShared
        ))
        arena.attachSlotBuffer(slotBuffer)
        let slot = try arena.slot(
            layer: layer, expert: expert, reader: reader,
            gateUpSourceOffset: gateUp.fileWeightOffset,
            gateUpScaleSourceOffset: gateUp.fileScaleOffset,
            downSourceOffset: down.fileWeightOffset,
            downScaleSourceOffset: down.fileScaleOffset
        )
        let slotPointer = slotBuffer.contents().bindMemory(to: UInt8.self, capacity: geometry.slotBytes)

        /// Every byte of a range, against the mmap the mixture reads.
        func compare(
            _ label: String, buffer: MTLBuffer, offset: UInt64, slotOffset: Int, length: Int
        ) {
            let source = buffer.contents().advanced(by: Int(offset))
                .bindMemory(to: UInt8.self, capacity: length)
            var differing = 0
            var firstDifference = -1
            for index in 0..<length where slotPointer[slot * geometry.slotBytes + slotOffset + index] != source[index] {
                if firstDifference < 0 { firstDifference = index }
                differing += 1
            }
            XCTAssertEqual(
                differing, 0,
                "\(label): \(differing) of \(length) bytes differ from the mmap"
                    + (firstDifference >= 0 ? ", first at \(firstDifference)" : "")
            )
        }
        compare(
            "gate/up weight", buffer: gateUp.buffer, offset: gateUp.baseOffset + gateUp.expertOffset,
            slotOffset: geometry.gateUpWeightOffset, length: geometry.gateUpWeightBytes
        )
        compare(
            "gate/up scale", buffer: gateUp.scaleBuffer,
            offset: gateUp.scaleBaseOffset + gateUp.scaleExpertOffset,
            slotOffset: geometry.gateUpScaleOffset, length: geometry.gateUpScaleBytes
        )
        compare(
            "down weight", buffer: down.buffer, offset: down.baseOffset + down.expertOffset,
            slotOffset: geometry.downWeightOffset, length: geometry.downWeightBytes
        )
        compare(
            "down scale", buffer: down.scaleBuffer,
            offset: down.scaleBaseOffset + down.scaleExpertOffset,
            slotOffset: geometry.downScaleOffset, length: geometry.downScaleBytes
        )
        // A slot of zeros would pass a comparison against another zeroed file,
        // so the weight range is also required to be non-trivial.
        XCTAssertGreaterThan(Set((0..<min(4096, geometry.gateUpWeightBytes))
            .map { slotPointer[slot * geometry.slotBytes + $0] }).count, 8)

        // And the PROJECTION, which is what the mixture actually consumes: the
        // slot read through `inkling_expert_row_f32` must agree with the HOST
        // rule (`Inkling2PackedExpertMatrix.project`), which is the oracle the
        // checkpoint's own reference matches.
        let (_, library, queue) = try environment()
        let hostSource = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let host = try Inkling2CPUForward(config: config, weights: hostSource)
        let metal = try Inkling2MetalForward(
            device: device, library: library, queue: queue, weights: weights, host: host
        )
        let scalars = Inkling2ScalarArena(device: device)
        defer { scalars.clear() }
        for (isGateUp, rows, columns) in [
            (true, 2 * config.moeIntermediateSize, config.hiddenSize),
            (false, config.hiddenSize, config.moeIntermediateSize)
        ] {
            let input = values(columns, seed: isGateUp ? 61 : 62)
            let inputBuffer = try buffer(device, input)
            let fromSlot = try XCTUnwrap(device.makeBuffer(
                length: rows * MemoryLayout<Float>.stride, options: .storageModeShared
            ))
            let bank = isGateUp ? gateUp : down
            let outerScale: Float = bank.layout.requiresAmaxDenominator && bank.denominator > 0
                ? bank.amax / bank.denominator : 1
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            try metal.slotExpertRow(
                encoder: encoder, slot: slotBuffer, slotBaseOffset: slot * geometry.slotBytes,
                address: geometry.slotAddress, isGateUp: isGateUp,
                input: inputBuffer, output: fromSlot, rows: rows, logicalColumns: columns,
                layout: bank.layout, outerScale: outerScale, arena: scalars
            )
            encoder.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }

            let resident = read(fromSlot, rows)
            let hostMatrix = try hostSource.expertMatrix(
                isGateUp ? .expertW13 : .expertW2, layer: layer, expert: expert
            )
            var worst: Float = 0
            var worstRow = 0
            var scale: Float = 0
            for row in 0..<rows {
                // A few rows through the host rule, not all of them: the host
                // dequantizes 2,304 x 2,304 values per call, and the first rows
                // already separate a wrong stride from an accumulation order.
                let expected: Float = row < 8 ? hostMatrix.project(row: row, input: input) : resident[row]
                scale = max(scale, abs(expected))
                let delta = abs(resident[row] - expected)
                if delta > worst { worst = delta; worstRow = row }
            }
            print(
                String(
                    format: "🔎 [inkling2 slot] %@: worst row %d of %d at %.2e absolute (scale %.2e)",
                    isGateUp ? "gate/up" : "down", worstRow, rows, worst, scale
                )
            )
            XCTAssertLessThanOrEqual(
                worst, max(1e-5, scale * 1e-5),
                "\(isGateUp ? "gate/up" : "down") row \(worstRow): a resident slot must project as the host rule"
            )
        }
        withExtendedLifetime(engine) {}
    }

    // MARK: Routing

    /// The router's selection and weighting against `Inkling2Math.route`.
    ///
    /// The fixture separates the bias's two possible roles. Expert 3 has the
    /// largest raw score and a moderate negative bias: it is still selected,
    /// so the bias cannot be dropping the true maximum, and its WEIGHT is the
    /// raw score's share rather than the steered one's (a softmax over steered
    /// values would give it a different number). Expert 5 has a small raw
    /// score and a large positive bias, so it is selected although it ranks
    /// low by score alone -- the bias does steer selection.
    func testTheRouterMatchesTheHostRule() throws {
        let (device, _, _) = try environment()
        let numExperts = 8, topK = 3, positions = 2
        let routeScale: Float = 2.5
        let base: [Float] = [0.9, 0.5, 0.3, 1.2, 0.2, 0.25, 0.1, 0.05]
        let bias: [Float] = [0.1, 0.1, 0.0, -0.4, 0.0, 0.9, 0.0, 0.0]
        // A second position with a different order, so a kernel that ignored
        // the position offset would fail.
        let second: [Float] = [0.05, 0.1, 0.25, 0.2, 1.2, 0.3, 0.5, 0.9]
        let scores = base + second

        let scoresBuffer = try buffer(device, scores)
        // The bias carries a leading pad: the checkpoint's bias lives partway
        // into its shard, and a kernel reading from zero would only pass if it
        // were first. The pad is wide-ranging so a kernel that ignored the
        // offset would move the selection.
        let biasPad = 3
        let biasBuffer = try buffer(device, [Float](repeating: 9.5, count: biasPad) + bias)
        let indicesBuffer = try buffer(device, [UInt32](repeating: 99, count: positions * topK))
        let weightsBuffer = try buffer(device, [Float](repeating: 0, count: positions * topK))
        let scalars = [UInt32(numExperts), UInt32(topK)]
        let scalarBuffers = try scalars.map { try buffer(device, [$0]) }
        let scaleBuffer = try buffer(device, [routeScale])
        // A non-zero bias offset: the checkpoint's bias lives partway into its
        // shard, and a kernel that read from zero would be exact only if it
        // happened to be first.
        let biasOffsetBuffer = try buffer(device, [UInt64(biasPad) * UInt64(MemoryLayout<Float>.stride)])
        // The kernel's scratch: warp sums, the ranks padded to a threadgroup
        // stride, the chosen ids, and one (rank, id) pair per warp.
        let rankStride = ((numExperts + 63) / 64) * 64
        try run("inkling_router_topk_f32", threads: (positions, 1, 1), threadgroup: (64, 1, 1),
                threadgroupMemory: (32 + rankStride + 32 + 16 + 16) * MemoryLayout<Float>.stride,
                byThreadgroup: true) { encoder in
            encoder.setBuffer(scoresBuffer, offset: 0, index: 0)
            encoder.setBuffer(biasBuffer, offset: 0, index: 1)
            encoder.setBuffer(indicesBuffer, offset: 0, index: 2)
            encoder.setBuffer(weightsBuffer, offset: 0, index: 3)
            for (index, b) in scalarBuffers.enumerated() { encoder.setBuffer(b, offset: 0, index: 4 + index) }
            encoder.setBuffer(scaleBuffer, offset: 0, index: 6)
            encoder.setBuffer(biasOffsetBuffer, offset: 0, index: 7)
        }
        let actualIndices = Array(UnsafeBufferPointer(
            start: indicesBuffer.contents().bindMemory(to: UInt32.self, capacity: positions * topK),
            count: positions * topK
        )).map(Int.init)
        let actualWeights = read(weightsBuffer, positions * topK)

        for position in 0..<positions {
            let row = Array(scores[(position * numExperts)..<((position + 1) * numExperts)])
            let expected = Inkling2Math.route(scores: row, bias: bias, topK: topK, routeScale: routeScale)
            XCTAssertEqual(
                Array(actualIndices[(position * topK)..<((position + 1) * topK)]), expected.indices,
                "position \(position) selection"
            )
            for slot in 0..<topK {
                XCTAssertEqual(
                    actualWeights[position * topK + slot], expected.weights[slot], accuracy: 1e-6,
                    "position \(position) weight \(slot)"
                )
            }
        }
        // The fixture separates the bias's roles: the top raw score is not selected
        // by rank alone, and the positively biased expert is.
        let first = Inkling2Math.route(scores: base, bias: bias, topK: topK, routeScale: routeScale)
        XCTAssertTrue(first.indices.contains(3), "the largest raw score stays selected despite a negative bias")
        XCTAssertTrue(first.indices.contains(5), "the positively biased expert is selected despite a small score")
        // The weights are the RAW scores' shares: steered ones would give
        // expert 5 (bias +0.9) a much larger weight than expert 3.
        let slot3 = try XCTUnwrap(first.indices.firstIndex(of: 3))
        let slot5 = try XCTUnwrap(first.indices.firstIndex(of: 5))
        XCTAssertGreaterThan(first.weights[slot3], first.weights[slot5])
    }

    // MARK: Device against the host graph

    /// One real checkpoint's attention stage, on the device and through the
    /// host graph, compared elementwise.
    ///
    /// The host forward is the oracle (it is what matches the checkpoint's
    /// Transformers reference) and it records its own intermediate values
    /// through `onInternal`, so the comparison does not re-derive any input:
    /// the same query, key, value, relative vector and sink the host used are
    /// staged from the host's captures. The device reads the same zero-copy
    /// shard bytes for the weights.
    ///
    /// Layer 0 is a SLIDING layer (the shared-norm branch); it is the first
    /// visit, whose state holds the whole short prompt.
    func testTheDeviceAttentionMatchesTheHostGraph() throws {
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let summary = try inkling2MetalReadySummary(try engine.getSummary())
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        var shardBuffers: [UInt32: MTLBuffer] = [:]
        shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let hostSource = Inkling2SnapshotWeights(config: config, catalog: catalog, shardBuffers: shardBuffers)
        let host = try Inkling2CPUForward(config: config, weights: hostSource)
        let deviceWeights = Inkling2DeviceWeights(config: config, catalog: catalog, shardBuffers: shardBuffers)
        let metal = try Inkling2MetalForward(
            device: device, library: library, queue: queue, weights: deviceWeights, host: host
        )
        let workspace = try Inkling2DeviceWorkspace(device: device, config: config)

        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        // Two tokens: the cache only needs to HOLD rows for the attention to
        // read them, and every extra position costs a host forward.
        let ids = try tokenizer.encode(text: "Hi there")
        for (position, id) in ids.enumerated() {
            _ = try host.forwardToken(token: UInt32(id), position: position)
        }
        let position = ids.count
        let layer = 0
        let state = host.states[0]

        // The host's own values for this stage, captured as it computes them.
        var hostScores: [Float] = []
        var hostWeights: [Float] = []
        var hostRaw: [Float] = []
        var hostQuery: [Float] = []
        var hostRelative: [Float] = []
        var hostSink: [Float] = []
        host.onInternal = { _, name, value in
            switch name {
            case "scores_head0": hostScores = value
            case "weights_head0": hostWeights = value
            case "attn_raw": hostRaw = value
            case "q_norm": hostQuery = value
            // The POST-clip vector, which is what the kernel's bias mixes: the
            // raw projection (`rel_linear`) is a different value.
            case "relative_states": hostRelative = value
            case "sink": hostSink = value
            default: break
            }
        }
        let queryInput = values(config.hiddenSize, seed: 41)
        let keyInput = values(config.hiddenSize, seed: 42)
        let valueInput = values(config.hiddenSize, seed: 43)
        let hostOutput = try host.attention(
            layer: layer, state: state, queryInput: queryInput,
            keyInput: keyInput, valueInput: valueInput, position: position
        )
        // The gate is applied after the capture, so `attn_raw` is the attention
        // kernel's own output -- exactly what the device kernel produces.
        XCTAssertEqual(hostRaw.count, config.numAttentionHeads * config.headDim)
        XCTAssertEqual(hostScores.count, state.keys.count)
        XCTAssertFalse(hostQuery.isEmpty)

        // The device: the same state staged, and the host's own captured
        // inputs (query, post-clip relative vector, sink) plus the same weights.
        let rows = try workspace.stage(state)
        XCTAssertEqual(rows, state.keys.count)

        // The query goes into the WORKSPACE, which is the buffer the attention
        // helper binds -- a separate buffer here would never be read, and the
        // kernel would run on a zeroed vector (which is what a first cut did).
        let queryPointer = workspace.query.contents().bindMemory(
            to: Float.self, capacity: hostQuery.count
        )
        for index in hostQuery.indices { queryPointer[index] = hostQuery[index] }
        let relativeBuffer = try buffer(device, hostRelative)
        let sinkBuffer = try buffer(device, hostSink)
        let bank = try hostSource.matrix(.attnRelLogitsProj, layer: layer)
        let bankBuffer = try buffer(device, bank)
        let outputBuffer = try buffer(
            device, [Float](repeating: 0, count: config.numAttentionHeads * config.headDim)
        )
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
        let arena = Inkling2ScalarArena(device: device)
        try metal.attention(
            encoder: encoder, workspace: workspace, state: state, rows: rows,
            position: position, relative: relativeBuffer, bank: bankBuffer,
            sink: sinkBuffer, output: outputBuffer, arena: arena
        )
        encoder.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if let error = commandBuffer.error { throw error }
        arena.clear()

        let deviceOutput = read(outputBuffer, config.numAttentionHeads * config.headDim)
        let headDim = config.headDim
        // Per head: a wrong KV-head mapping is right on head 0 and wrong from
        // the first head that shares a different KV head, so an aggregate
        // number would not say which.
        var worstHead = 0
        var worstError: Float = 0
        for head in 0..<config.numAttentionHeads {
            let range = (head * headDim)..<((head + 1) * headDim)
            let scale = hostRaw[range].reduce(Float(0)) { max($0, abs($1)) }
            let delta = zip(deviceOutput[range], hostRaw[range]).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
            let error = scale > 0 ? delta / scale : delta
            if error > worstError { worstError = error; worstHead = head }
        }
        // Every head, not only the worst: a wrong KV-head mapping is exact on
        // the first head of each group and wrong on the rest, which a single
        // worst-head number cannot distinguish from a smooth numeric drift.
        let perHead: [String] = (0..<config.numAttentionHeads).map { head in
            let range = (head * headDim)..<((head + 1) * headDim)
            let scale = hostRaw[range].reduce(Float(0)) { max($0, abs($1)) }
            let delta = zip(deviceOutput[range], hostRaw[range]).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
            return String(format: "%d:%.1e", head, scale > 0 ? delta / scale : delta)
        }
        print("🔎 [inkling2 device] attention per head: \(perHead.joined(separator: " "))")
        print("🔎 [inkling2 device] attention: worst head \(worstHead) at \(worstError) relative over \(rows) row(s)")
        XCTAssertLessThanOrEqual(worstError, 1e-4, "head \(worstHead) of the device attention against the host graph")
        withExtendedLifetime(engine) {}
    }

    // MARK: The INT8 KV attention

    /// The INT8 attention over a cache the HOST quantized, against the host
    /// rule's own dequantization (`stored * scale`), on a fixture where every
    /// plausible bug is visible:
    ///
    ///   * `headDim = 8` and a 32-lane threadgroup, so the strided loops' tails
    ///     run and a lane count assumed equal to the head width fails;
    ///   * two KV heads over four query heads, so a wrong KV-head mapping is
    ///     exact on every second head and wrong from the first one that shares;
    ///   * per-(row, head) scales of DIFFERENT magnitudes, so a row-wide scale
    ///     (or one read at the wrong stride) changes the score;
    ///   * `position` one past `windowStart + rows`, so the last row is at a
    ///     negative distance and its bias must be zero.
    ///
    /// The rows are quantized by `Inkling2KVQuantization.stored`, which is the
    /// same contract the kernel reads, so this also pins the two sides to each
    /// other rather than to a fixture of hand-written bytes.
    func testTheInt8AttentionMatchesTheHostRule() throws {
        let (device, _, _) = try environment()
        let heads = 4, kvHeads = 2, headDim = 8
        let kvWidth = kvHeads * headDim
        let keyRows = 5, dRel = 3, extent = 6
        let windowStart = 3, position = 6

        let query = values(heads * headDim, seed: 71)
        let keyRowsFloat: [[Float]] = (0..<keyRows).map { row in
            values(kvWidth, seed: 72 + row)
        }
        let valueRowsFloat: [[Float]] = (0..<keyRows).map { row in
            // A wider range than the keys: a dropped value scale is then a
            // visible error rather than a rounding difference.
            values(kvWidth, seed: 82 + row).map { $0 * 6 }
        }
        // The rows are quantized by the HOST cache, per (row, KV head), so this
        // pins the kernel to the same contract the sequence writes rather than
        // to a fixture of hand-written bytes.
        let state = Inkling2VisitState(
            isFullAttention: true, window: extent, stateWidths: [kvWidth, kvWidth, 64, 64],
            historyDepth: 3, maxRows: keyRows, storage: .int8, heads: kvHeads
        )
        for row in 0..<keyRows {
            _ = try state.append(key: keyRowsFloat[row], value: valueRowsFloat[row])
        }
        let relative = values(heads * dRel, seed: 92)
        let bank = values(dRel * extent, seed: 93)
        let sink = values(heads, seed: 94)

        var keyBytes = [Int8](repeating: 0, count: keyRows * kvWidth)
        var valueBytes = [Int8](repeating: 0, count: keyRows * kvWidth)
        var keyScaleBits = [UInt16](repeating: 0, count: keyRows * kvHeads)
        var valueScaleBits = [UInt16](repeating: 0, count: keyRows * kvHeads)
        for row in 0..<keyRows {
            let key = try XCTUnwrap(state.quantizedKey(row))
            let value = try XCTUnwrap(state.quantizedValue(row))
            keyBytes.replaceSubrange((row * kvWidth)..<((row + 1) * kvWidth), with: key.stored)
            valueBytes.replaceSubrange((row * kvWidth)..<((row + 1) * kvWidth), with: value.stored)
            keyScaleBits.replaceSubrange((row * kvHeads)..<((row + 1) * kvHeads), with: key.scales)
            valueScaleBits.replaceSubrange((row * kvHeads)..<((row + 1) * kvHeads), with: value.scales)
        }

        let queryBuffer = try buffer(device, query)
        let keyBuffer = try bytes(device, keyBytes)
        let valueBuffer = try bytes(device, valueBytes)
        let keyScaleBuffer = try bits(device, keyScaleBits)
        let valueScaleBuffer = try bits(device, valueScaleBits)
        let relativeBuffer = try buffer(device, relative)
        let bankBuffer = try buffer(device, bank)
        let sinkBuffer = try buffer(device, sink)
        let outputBuffer = try buffer(device, [Float](repeating: 0, count: heads * headDim))
        let dumpBuffer = try buffer(device, [Float](repeating: 0, count: keyRows))
        let constants = try [
            UInt32(heads), UInt32(heads / kvHeads), UInt32(headDim), UInt32(kvWidth),
            UInt32(keyRows), UInt32(windowStart), UInt32(position), UInt32(dRel), UInt32(extent)
        ].map { try buffer(device, [$0]) }
        let dumps = try flag(device, false)
        try run(
            "inkling_attention_int8_f32", threads: (heads, 1, 1), threadgroup: (32, 1, 1),
            threadgroupMemory: (32 + keyRows) * MemoryLayout<Float>.stride, byThreadgroup: true
        ) { encoder in
            encoder.setBuffer(queryBuffer, offset: 0, index: 0)
            encoder.setBuffer(keyBuffer, offset: 0, index: 1)
            encoder.setBuffer(valueBuffer, offset: 0, index: 2)
            encoder.setBuffer(keyScaleBuffer, offset: 0, index: 3)
            encoder.setBuffer(valueScaleBuffer, offset: 0, index: 4)
            encoder.setBuffer(relativeBuffer, offset: 0, index: 5)
            encoder.setBuffer(bankBuffer, offset: 0, index: 6)
            encoder.setBuffer(sinkBuffer, offset: 0, index: 7)
            encoder.setBuffer(outputBuffer, offset: 0, index: 8)
            for (index, constant) in constants.enumerated() {
                encoder.setBuffer(constant, offset: 0, index: 9 + index)
            }
            encoder.setBuffer(dumpBuffer, offset: 0, index: 18)
            encoder.setBuffer(dumps, offset: 0, index: 19)
        }
        let actual = read(outputBuffer, heads * headDim)

        // The host rule, element by element: `stored * scale` per element, a
        // softmax over the rows plus the sink, then the weighted value rows.
        let scaling = 1 / Float(headDim).squareRoot()
        var expected = [Float](repeating: 0, count: heads * headDim)
        for head in 0..<heads {
            let kvHead = head / (heads / kvHeads)
            var scores = [Float](repeating: 0, count: keyRows)
            for row in 0..<keyRows {
                var dot: Float = 0
                for dimension in 0..<headDim {
                    let byte = keyBytes[row * kvWidth + kvHead * headDim + dimension]
                    dot += query[head * headDim + dimension]
                        * Inkling2KVQuantization.load(byte, scale: keyScaleBits[row * kvHeads + kvHead])
                }
                let distance = position - (windowStart + row)
                var bias: Float = 0
                if distance >= 0, distance < extent {
                    for r in 0..<dRel { bias += relative[head * dRel + r] * bank[r * extent + distance] }
                }
                scores[row] = dot * scaling + bias
            }
            var combined = scores
            combined.append(sink[head])
            let maximum = combined.max() ?? 0
            let exponentials = combined.map { exp($0 - maximum) }
            let denominator = exponentials.reduce(0, +)
            for row in 0..<keyRows {
                let weight = exponentials[row] / denominator
                for dimension in 0..<headDim {
                    let byte = valueBytes[row * kvWidth + kvHead * headDim + dimension]
                    expected[head * headDim + dimension] += weight
                        * Inkling2KVQuantization.load(byte, scale: valueScaleBits[row * kvHeads + kvHead])
                }
            }
        }
        for index in actual.indices {
            XCTAssertEqual(actual[index], expected[index], accuracy: 2e-5, "element \(index)")
        }
        // The fixture is not degenerate: the four heads disagree, and the
        // output is not the sink-only zero vector a missing row would leave.
        XCTAssertGreaterThan(Set((0..<heads).map { actual[$0 * headDim] }).count, 1)
        XCTAssertGreaterThan(abs(actual[0]), 1e-4)
    }

    /// An INT8 visit stages its rows as BYTES plus a per-head scale block, and
    /// a visit in the other storage is refused rather than misread.
    ///
    /// The workspace is where the storage choice is spent on memory: the INT8
    /// staging buffer is a quarter of the FP32 one, and the scales are a small
    /// block beside it rather than being decoded into the rows.
    func testAnInt8VisitStagesItsCompactRows() throws {
        let (device, _, _) = try environment()
        let config = try Inkling2Config.decode(jsonData: Data(Inkling2ConfigTests.smallJSON.utf8))
        let kvWidth = config.numKeyValueHeads * config.headDim
        let capacity = 6
        let quantized = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: capacity, storage: .int8
        )
        let reference = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: capacity, storage: .float32
        )
        XCTAssertEqual(quantized.stagedStorage, .int8)
        XCTAssertEqual(reference.stagedStorage, .float32)
        XCTAssertEqual(quantized.stagedKeys.length * 4, reference.stagedKeys.length)
        XCTAssertEqual(quantized.stagedValues.length * 4, reference.stagedValues.length)

        let state = Inkling2VisitState(
            isFullAttention: true, window: 8, stateWidths: [kvWidth, kvWidth, 64, 64],
            historyDepth: 3, maxRows: capacity, storage: .int8, heads: config.numKeyValueHeads
        )
        // The second KV head is two orders of magnitude larger than the first,
        // so a row-wide scale (or a scale block read at the wrong stride) is a
        // different set of numbers rather than a rounding difference.
        let headWidth = kvWidth / config.numKeyValueHeads
        func row(seed: Int) -> [Float] {
            let base = values(kvWidth, seed: seed)
            return (0..<kvWidth).map { index in
                index < headWidth ? base[index] * 0.01 : base[index]
            }
        }
        for index in 0..<3 {
            _ = try state.append(key: row(seed: 100 + index), value: row(seed: 110 + index))
        }
        let rows = try quantized.stage(state)
        XCTAssertEqual(rows, 3)

        let keyPointer = quantized.stagedKeys.contents().bindMemory(
            to: Int8.self, capacity: rows * kvWidth
        )
        let valuePointer = quantized.stagedValues.contents().bindMemory(
            to: Int8.self, capacity: rows * kvWidth
        )
        let keyScalePointer = quantized.stagedKeyScales.contents().bindMemory(
            to: UInt16.self, capacity: rows * config.numKeyValueHeads
        )
        let valueScalePointer = quantized.stagedValueScales.contents().bindMemory(
            to: UInt16.self, capacity: rows * config.numKeyValueHeads
        )
        for row in 0..<rows {
            let key = try XCTUnwrap(state.quantizedKey(row))
            let value = try XCTUnwrap(state.quantizedValue(row))
            XCTAssertEqual(
                Array(UnsafeBufferPointer(start: keyPointer + row * kvWidth, count: kvWidth)),
                key.stored, "row \(row) key bytes"
            )
            XCTAssertEqual(
                Array(UnsafeBufferPointer(start: valuePointer + row * kvWidth, count: kvWidth)),
                value.stored, "row \(row) value bytes"
            )
            XCTAssertEqual(
                Array(UnsafeBufferPointer(
                    start: keyScalePointer + row * config.numKeyValueHeads,
                    count: config.numKeyValueHeads
                )),
                key.scales, "row \(row) key scales"
            )
            XCTAssertEqual(
                Array(UnsafeBufferPointer(
                    start: valueScalePointer + row * config.numKeyValueHeads,
                    count: config.numKeyValueHeads
                )),
                value.scales, "row \(row) value scales"
            )
            // The heads are scaled SEPARATELY; a row-wide scale would give the
            // same bits for both.
            XCTAssertNotEqual(Set(key.scales).count, 1, "row \(row) shares one scale across heads")
        }

        // A visit in the other storage is a wrong number, not an error the GPU
        // would report, so staging must refuse it.
        let plain = Inkling2VisitState(
            isFullAttention: true, window: 8, stateWidths: [kvWidth, kvWidth, 64, 64],
            historyDepth: 3, maxRows: capacity, storage: .float32, heads: config.numKeyValueHeads
        )
        _ = try plain.append(key: values(kvWidth, seed: 7), value: values(kvWidth, seed: 8))
        XCTAssertThrowsError(try quantized.stage(plain)) { error in
            XCTAssertTrue(
                "\(error)".contains("float32"),
                "the refusal must name the storage it was handed, got: \(error)"
            )
        }
    }

    /// The whole attention half against the host's `attention`, on the real
    /// checkpoint: after this the half is checked stage by stage rather than
    /// only at its kernel.
    ///
    /// Two host forwards over the same weights, because both sides MUTATE the
    /// visit's convolution history: one is the oracle, the other is the
    /// device driver's reference for its small host-side pieces. Sharing one
    /// would make the second side read a history the first had already pushed.
    func testTheDeviceAttentionHalfMatchesTheHost() throws {
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let summary = try inkling2MetalReadySummary(try engine.getSummary())
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        var shardBuffers: [UInt32: MTLBuffer] = [:]
        shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(config: config, catalog: catalog, shardBuffers: shardBuffers)
        let oracle = try Inkling2CPUForward(config: config, weights: source)
        let reference = try Inkling2CPUForward(config: config, weights: source)
        let deviceWeights = Inkling2DeviceWeights(config: config, catalog: catalog, shardBuffers: shardBuffers)
        let metal = try Inkling2MetalForward(
            device: device, library: library, queue: queue, weights: deviceWeights, host: reference
        )
        let workspace = try Inkling2DeviceWorkspace(device: device, config: config)

        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let ids = try tokenizer.encode(text: "Hi there")
        for (position, id) in ids.enumerated() {
            _ = try oracle.forwardToken(token: UInt32(id), position: position)
            _ = try reference.forwardToken(token: UInt32(id), position: position)
        }
        let position = ids.count
        let layer = 0
        let queryInput = values(config.hiddenSize, seed: 51)
        let keyInput = values(config.hiddenSize, seed: 52)
        let valueInput = values(config.hiddenSize, seed: 53)

        func rel(_ mine: [Float], _ reference: [Float]) -> Float {
            guard !reference.isEmpty, mine.count == reference.count else { return .infinity }
            let scale = reference.reduce(Float(0)) { max($0, abs($1)) }
            return zip(mine, reference).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) } / max(scale, 1e-9)
        }

        // The device half's own stages, read back from the workspace after it runs.
        let actual = try metal.attentionHalf(
            layer: layer, state: reference.states[0], queryInput: queryInput,
            keyInput: keyInput, valueInput: valueInput, position: position, workspace: workspace,
            dumpsAttentionScores: true
        )
        // The ORACLE runs LAST: `attention` appends a KV row to the state it is
        // given, so running it first left the device half reading a state with
        // one row fewer than the host attended over -- and a row the kernel
        // never visited reads as an exact zero.
        var oracleStages: [String: [Float]] = [:]
        oracle.onInternal = { _, name, value in oracleStages[name] = value }
        let expected = try oracle.attention(
            layer: layer, state: oracle.states[0], queryInput: queryInput,
            keyInput: keyInput, valueInput: valueInput, position: position
        )

        let scale = expected.reduce(Float(0)) { max($0, abs($1)) }
        let worst = zip(actual, expected).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        print("🔎 [inkling2 device] attention half: \(worst / scale) relative")
        // Which stage diverges: each device workspace buffer against the host's
        // capture of the same named value.
        func stageError(_ name: String, _ mine: [Float], _ reference: [Float]) -> String {
            guard !reference.isEmpty else { return "\(name): no reference" }
            let stageScale = reference.reduce(Float(0)) { max($0, abs($1)) }
            let delta = zip(mine, reference).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
            return String(format: "%@:%.2e", name, stageScale > 0 ? delta / stageScale : delta)
        }
        let stageRows: [String] = [
            stageError("q_norm", metal.readBack(workspace.query, count: config.swaNumAttentionHeads * config.swaHeadDim),
                       oracleStages["q_norm"] ?? []),
            // The clipped key and the normed value are the CONVOLVED buffers: the
            // projection buffers hold the pre-convolution values the visit's
            // history takes.
            stageError("k_norm", metal.readBack(workspace.convolvedKey, count: config.swaNumKeyValueHeads * config.swaHeadDim),
                       oracleStages["k_norm"] ?? []),
            stageError("v_norm", metal.readBack(workspace.convolvedValue, count: config.swaNumKeyValueHeads * config.swaHeadDim),
                       oracleStages["v_norm"] ?? []),
            stageError("relative", metal.readBack(workspace.relativeStates, count: config.swaNumAttentionHeads * config.dRel),
                       oracleStages["relative_states"] ?? []),
            stageError("sink", metal.readBack(workspace.sinkLogits, count: config.swaNumAttentionHeads),
                       oracleStages["sink"] ?? []),
            // The workspace buffer holds the RAW output only until the gate runs,
            // and it is multiplied in place: read after the whole half, it is
            // `attn_gated`, so comparing it against `attn_raw` compares two
            // different stages.
            stageError("attn_gated", metal.readBack(workspace.attentionOutput, count: config.swaNumAttentionHeads * config.swaHeadDim),
                       oracleStages["attn_gated"] ?? [])
        ]
        print("🔎 [inkling2 device] stages: " + stageRows.joined(separator: " "))
        // The attention's scores, head 0: the bias against the softmax against
        // the value fold, separated instead of inferred from their product.
        let hostScores = oracleStages["scores_head0"] ?? []
        if !hostScores.isEmpty {
            let deviceScores = metal.readBack(workspace.scoreDump, count: hostScores.count)
            print("🔎 [inkling2 device] scores_head0: \(rel(deviceScores, hostScores))")
            print("🔎 [inkling2 device]   host  \(hostScores.prefix(6))")
            print("🔎 [inkling2 device]   device \(deviceScores.prefix(6))")
        }
        // The projection inputs are verified: they are the stages the half gets
        // right, and a regression there must fail.
        for (name, reference) in [
            ("q_norm", oracleStages["q_norm"] ?? []),
            ("k_norm", oracleStages["k_norm"] ?? []),
            ("v_norm", oracleStages["v_norm"] ?? [])
        ] {
            guard !reference.isEmpty else { continue }
            // The full projected width, which is what the host captures: a
            // head count alone makes the lengths disagree and `rel` report inf.
            let mine = name == "q_norm"
                ? metal.readBack(workspace.query, count: config.swaNumAttentionHeads * config.swaHeadDim)
                : metal.readBack(
                    name == "k_norm" ? workspace.convolvedKey : workspace.convolvedValue,
                    count: config.swaNumKeyValueHeads * config.swaHeadDim
                )
            XCTAssertLessThanOrEqual(rel(mine, reference), 1e-3, "\(name) against the host")
        }

        // The whole half, end to end. It was expected-failure until the two
        // state mutations that ran before their command buffer were moved after
        // it: the KV row and the convolution histories were read from buffers
        // the GPU had not written yet, which is exact for the first rows and
        // wrong from the point a convolution reads them.
        XCTAssertLessThanOrEqual(worst / scale, 2e-3, "the device attention half against the host")
        withExtendedLifetime(engine) {}
    }

    /// Bisects a GPU fault by running the attention half's stages ONE COMMAND
    /// BUFFER AT A TIME on a fabricated state, so the stage that faults is the
    /// one that was running when the error came back -- an asynchronous fault in
    /// one buffer names nothing.
    ///
    /// It also covers a class the parity case cannot: every stage must run
    /// without an out-of-bounds bind at the checkpoint's real tensor offsets,
    /// which are NOT 256-byte aligned (that is what a first cut got wrong).
    func testEveryAttentionStageRunsWithoutAFault() throws {
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let summary = try inkling2MetalReadySummary(try engine.getSummary())
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        var shardBuffers: [UInt32: MTLBuffer] = [:]
        shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(config: config, catalog: catalog, shardBuffers: shardBuffers)
        let host = try Inkling2CPUForward(config: config, weights: source)
        let deviceWeights = Inkling2DeviceWeights(config: config, catalog: catalog, shardBuffers: shardBuffers)
        let metal = try Inkling2MetalForward(
            device: device, library: library, queue: queue, weights: deviceWeights, host: host
        )
        let workspace = try Inkling2DeviceWorkspace(device: device, config: config)

        // A fabricated state: three rows of KV, no host forward needed.
        let layer = 0
        let heads = config.swaNumAttentionHeads
        let kvHeads = config.swaNumKeyValueHeads
        let headDim = config.swaHeadDim
        let state = Inkling2VisitState(
            isFullAttention: false, window: config.slidingWindowSize,
            stateWidths: [kvHeads * headDim, kvHeads * headDim, config.hiddenSize, config.hiddenSize],
            historyDepth: config.convKernelSize - 1
        )
        for row in 0..<3 {
            _ = try state.append(
                key: values(kvHeads * headDim, seed: 60 + row),
                value: values(kvHeads * headDim, seed: 70 + row)
            )
        }

        // ONE buffer per stage, so an asynchronous fault names the stage that
        // was running. The arena outlives each commit for the same reason the
        // driver's does: a dispatch reads its scalar arguments when the GPU runs
        // it, and a freed one is an address fault.
        func runStage(_ name: String, _ encode: (MTLComputeCommandEncoder, Inkling2ScalarArena) throws -> Void) throws {
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            let arena = Inkling2ScalarArena(device: device)
            do {
                try encode(encoder, arena)
            } catch {
                encoder.endEncoding()
                XCTFail("stage '\(name)' threw while encoding: \(error)")
                return
            }
            encoder.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            XCTAssertNil(commandBuffer.error, "stage '\(name)' faulted: \(String(describing: commandBuffer.error))")
            arena.clear()
        }

        let queryInput = values(config.hiddenSize, seed: 41)
        let keyInput = values(config.hiddenSize, seed: 42)
        let valueInput = values(config.hiddenSize, seed: 43)
        func staging(_ buffer: MTLBuffer, _ input: [Float]) -> MTLBuffer {
            let pointer = buffer.contents().bindMemory(to: Float.self, capacity: input.count)
            for index in input.indices { pointer[index] = input[index] }
            return buffer
        }
        let queryInputBuffer = try staging(workspace.queryInput, queryInput)
        let keyInputBuffer = try staging(workspace.keyInput, keyInput)
        let valueInputBuffer = try staging(workspace.valueInput, valueInput)

        try runStage("wq") { encoder, arena in
            try metal.gemm(
                encoder: encoder, role: .attnWqDu, layer: layer,
                input: queryInputBuffer, inputOffset: 0, output: workspace.query, outputOffset: 0,
                rows: heads * headDim, columns: config.hiddenSize,
                arena: arena
            )
        }
        try runStage("q clip") { encoder, arena in
            let scale = try deviceWeights.tensor(.attnQL2ClipScale, layer: layer)
            try metal.l2Clip(
                encoder: encoder, vector: workspace.query, vectorOffset: 0,
                scale: scale.buffer, scaleOffset: Int(scale.offset),
                headDim: headDim, heads: heads, threshold: config.qkL2ClipThreshold, tau: 1,
                arena: arena
            )
        }
        try runStage("wk") { encoder, arena in
            try metal.gemm(
                encoder: encoder, role: .attnWkDv, layer: layer,
                input: keyInputBuffer, inputOffset: 0, output: workspace.key, outputOffset: 0,
                rows: kvHeads * headDim, columns: config.hiddenSize,
                arena: arena
            )
        }
        try runStage("k conv") { encoder, arena in
            try metal.convolve(
                encoder: encoder, state: state, index: 0,
                values: workspace.key, valuesCount: kvHeads * headDim, dynamicInput: keyInput,
                layer: layer, isFull: false, headDim: headDim, output: workspace.convolvedKey, arena: arena
            )
        }
        try runStage("wv") { encoder, arena in
            try metal.gemm(
                encoder: encoder, role: .attnWvDv, layer: layer,
                input: valueInputBuffer, inputOffset: 0, output: workspace.value, outputOffset: 0,
                rows: kvHeads * headDim, columns: config.hiddenSize,
                arena: arena
            )
        }
        try runStage("v conv") { encoder, arena in
            try metal.convolve(
                encoder: encoder, state: state, index: 1,
                values: workspace.value, valuesCount: kvHeads * headDim, dynamicInput: valueInput,
                layer: layer, isFull: false, headDim: headDim, output: workspace.convolvedValue, arena: arena
            )
        }
        try runStage("v norm") { encoder, arena in
            try metal.headNorm(
                encoder: encoder, vector: workspace.value, headDim: headDim, heads: kvHeads, arena: arena
            )
        }
        try runStage("attention") { encoder, arena in
            let relative = try staging(
                workspace.relativeStates, [Float](repeating: 0.01, count: heads * config.dRel)
            )
            let bank = try staging(
                workspace.bank, [Float](repeating: 0.02, count: config.dRel * config.slidingWindowSize)
            )
            let sink = try staging(workspace.sinkLogits, [Float](repeating: 0.5, count: heads))
            let rows = try workspace.stage(state)
            try metal.attention(
                encoder: encoder, workspace: workspace, state: state, rows: rows,
                position: 3, relative: relative, bank: bank, sink: sink,
                output: workspace.attentionOutput, arena: arena
            )
        }
        try runStage("gate") { encoder, arena in
            try metal.gateMultiply(
                encoder: encoder, output: workspace.attentionOutput,
                gate: workspace.gate, count: heads * headDim, arena: arena
            )
        }
        withExtendedLifetime(engine) {}
    }

    // MARK: The block read

    /// The block-attention residual read against the host rule, with TWO
    /// queries (so the query offset is exercised) and a stack of three rows plus
    /// the partial.
    func testTheBlockReadMatchesTheHostRule() throws {
        let (device, _, _) = try environment()
        let width = 100, stackRows = 3, queries = 2
        // The kernel's staged slots are fixed at 64 rows, so this fixture is
        // inside them (a real stack is tens of entries).
        XCTAssertLessThan(stackRows + 1, 64)
        let stack = values(stackRows * width, seed: 13)
        let partial = values(width, seed: 14)
        let queryRows = values(queries * width, seed: 15)
        let stackBuffer = try buffer(device, stack)
        let partialBuffer = try buffer(device, partial)
        let queryBuffer = try buffer(device, queryRows)
        let outputBuffer = try buffer(device, [Float](repeating: 0, count: queries * width))
        let stackRowsBuffer = try buffer(device, [UInt32(stackRows)])
        let widthBuffer = try buffer(device, [UInt32(width)])
        // 32 warp sums, then 64 weights and 64 inverse norms the kernel stages
        // past them (the stack is a few rows; the slots are fixed).
        try run("inkling_block_read_f32", threads: (queries, 1, 1), threadgroup: (64, 1, 1),
                threadgroupMemory: 160 * MemoryLayout<Float>.stride, byThreadgroup: true) { encoder in
            encoder.setBuffer(stackBuffer, offset: 0, index: 0)
            encoder.setBuffer(partialBuffer, offset: 0, index: 1)
            encoder.setBuffer(queryBuffer, offset: 0, index: 2)
            encoder.setBuffer(outputBuffer, offset: 0, index: 3)
            encoder.setBuffer(stackRowsBuffer, offset: 0, index: 4)
            encoder.setBuffer(widthBuffer, offset: 0, index: 5)
        }
        let actual = read(outputBuffer, queries * width)
        let stackIRows: [[Float]] = (0..<stackRows).map { row in
            Array(stack[(row * width)..<((row + 1) * width)])
        }
        let queryVectors: [[Float]] = (0..<queries).map { index in
            Array(queryRows[(index * width)..<((index + 1) * width)])
        }
        let expected = Inkling2Math.blockResidualRead(
            blockStates: stackIRows, partial: partial, queries: queryVectors
        )
        for query in 0..<queries {
            for index in 0..<width {
                XCTAssertEqual(
                    actual[query * width + index], expected[query][index], accuracy: 2e-5,
                    "query \(query) element \(index)"
                )
            }
        }
    }

    /// The same read at the PUBLISHED width against the rule the graph actually
    /// runs (`blockResidualReadVectorized`, not the scalar definition the case
    /// above uses), with the stack depth a live visit hands it and one query --
    /// the MLP half's shape (slice 46).
    ///
    /// The kernel's reduction order differs from vDSP's, so the bar is relative
    /// and generous; what it catches is an offset, a row order or an eps.
    func testTheBlockReadMatchesTheGraphsRuleAtThePublishedWidth() throws {
        let (device, _, _) = try environment()
        let width = 2_304, stackRows = 5, queries = 1
        XCTAssertLessThan(stackRows + 1, 64, "the kernel's staged slots")
        let stack = values(stackRows * width, seed: 71)
        let partial = values(width, seed: 72)
        let queryRows = values(queries * width, seed: 73)
        let stackBuffer = try buffer(device, stack)
        let partialBuffer = try buffer(device, partial)
        let queryBuffer = try buffer(device, queryRows)
        let outputBuffer = try buffer(device, [Float](repeating: 0, count: queries * width))
        let stackRowsBuffer = try buffer(device, [UInt32(stackRows)])
        let widthBuffer = try buffer(device, [UInt32(width)])
        try run("inkling_block_read_f32", threads: (queries, 1, 1), threadgroup: (64, 1, 1),
                threadgroupMemory: 160 * MemoryLayout<Float>.stride, byThreadgroup: true) { encoder in
            encoder.setBuffer(stackBuffer, offset: 0, index: 0)
            encoder.setBuffer(partialBuffer, offset: 0, index: 1)
            encoder.setBuffer(queryBuffer, offset: 0, index: 2)
            encoder.setBuffer(outputBuffer, offset: 0, index: 3)
            encoder.setBuffer(stackRowsBuffer, offset: 0, index: 4)
            encoder.setBuffer(widthBuffer, offset: 0, index: 5)
        }
        let actual = read(outputBuffer, queries * width)
        let stackIRows: [[Float]] = (0..<stackRows).map { row in
            Array(stack[(row * width)..<((row + 1) * width)])
        }
        let expected = Inkling2Math.blockResidualReadVectorized(
            blockStates: stackIRows, partial: partial, queries: [Array(queryRows[0..<width])]
        )[0]
        let scale = expected.reduce(Float(0)) { max($0, abs($1)) }
        let worst = zip(actual, expected).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        print(
            String(
                format: "\u{1F50E} [inkling2 device] block read at %d x %d rows: %.2e relative",
                width, stackRows, worst / scale
            )
        )
        XCTAssertLessThanOrEqual(worst / scale, 1e-4, "the read against the graph's own rule")
    }

    /// The controller gate's joined input: two unweighted norms sharing ONE
    /// buffer, the second written at the first's byte offset (slice 46).
    ///
    /// This is the binding that has no error path: an offset dropped or doubled
    /// writes one row over the other, and the gate then projects a vector whose
    /// second half is the first's -- a plausible-looking vector with the wrong
    /// message in it.
    /// The controller gate's rank-wide vector, in ONE dispatch, against the
    /// host's own rule at the published widths: `Wdown · [norm(current);
    /// norm(message)]`, where the norm is unweighted and the matrix is the
    /// checkpoint's BF16.
    ///
    /// The two things that make this kernel different from the host are exactly
    /// what it has to prove: the norms are computed INLINE (the host
    /// materializes a 2*width joined vector) and the projection is strided
    /// across 64 lanes (the host runs one vDSP dot per row). A matrix read one
    /// `width` late, a joined half swapped, or an inverse RMS applied to the
    /// wrong row all move the vector, and none of them is an error the encoder
    /// can see.
    func testTheFusedGateVectorIsTheHostRuleAtThePublishedWidths() throws {
        let (device, _, _) = try environment()
        let width = 2_304, rank = 64
        let current = values(width, seed: 81)
        let message = values(width, seed: 82).map { $0 * 2 }
        // The gate's matrix is BF16 in the checkpoint, behind a two-value pad so
        // the constant byte offset is exercised the way a shard's is.
        let down = values(rank * 2 * width, seed: 83)
        var downBytes = [UInt16](repeating: 0, count: 2)
        for value in down {
            let bits = value.bitPattern
            let rounding = UInt32(0x7FFF) + ((bits >> 16) & 1)
            downBytes.append(UInt16(truncatingIfNeeded: (bits + rounding) >> 16))
        }
        let downBuffer = try XCTUnwrap(device.makeBuffer(
            bytes: downBytes, length: downBytes.count * MemoryLayout<UInt16>.stride,
            options: .storageModeShared
        ))
        let roundedDown = downBytes.dropFirst(2).map { Float(bitPattern: UInt32($0) << 16) }
        let currentBuffer = try buffer(device, current)
        let messageBuffer = try buffer(device, message)
        let outputBuffer = try buffer(device, [Float](repeating: 0, count: rank))
        let widthBuffer = try buffer(device, [UInt32(width)])
        let epsBuffer = try buffer(device, [Float(1e-6)])
        let offsetBuffer = try buffer(device, [UInt64(2 * MemoryLayout<UInt16>.stride)])
        try run("inkling_gate_vector_f32", threads: (rank, 1, 1), threadgroup: (64, 1, 1),
                threadgroupMemory: 32 * MemoryLayout<Float>.stride, byThreadgroup: true) { encoder in
            encoder.setBuffer(currentBuffer, offset: 0, index: 0)
            encoder.setBuffer(messageBuffer, offset: 0, index: 1)
            encoder.setBuffer(downBuffer, offset: 0, index: 2)
            encoder.setBuffer(outputBuffer, offset: 0, index: 3)
            encoder.setBuffer(widthBuffer, offset: 0, index: 4)
            encoder.setBuffer(epsBuffer, offset: 0, index: 5)
            encoder.setBuffer(offsetBuffer, offset: 0, index: 6)
        }
        let actual = read(outputBuffer, rank)
        let joined = Inkling2Math.rmsNorm(current, eps: 1e-6)
            + Inkling2Math.rmsNorm(message, eps: 1e-6)
        let expected = Inkling2Math.linear(roundedDown, joined, rows: rank)
        let scale = expected.reduce(Float(0)) { max($0, abs($1)) }
        let worst = zip(actual, expected).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        print(
            String(
                format: "\u{1F50E} [inkling2 device] gate vector at %d x %d: %.2e relative",
                rank, 2 * width, worst / scale
            )
        )
        XCTAssertGreaterThan(scale, 0, "the fixture must not be all zeros")
        XCTAssertLessThanOrEqual(worst / scale, 1e-4, "the gate's down projection")
    }

    /// The gate's apply, in ONE dispatch, against the host's rule -- and IN
    /// PLACE, which is the form the visit uses (`attnReads` is both the input
    /// row and the output row).
    ///
    /// The projection is a 64-wide dot per output element in both forms, so this
    /// is the case where a transposed matrix (a row-major [width][rank] read as
    /// [rank][width]) is the plausible bug -- and it would still produce
    /// plausible-looking gates.
    func testTheFusedGateApplyIsTheHostRuleAndInPlace() throws {
        let (device, _, _) = try environment()
        let width = 2_304, rank = 64
        let current = values(width, seed: 84)
        let message = values(width, seed: 85).map { $0 * 2 }
        let gate = values(rank, seed: 86)
        func projection(_ seed: Int) -> (bytes: [UInt16], rounded: [Float]) {
            var bytes = [UInt16](repeating: 0, count: 3)
            for value in values(width * rank, seed: seed) {
                let bits = value.bitPattern
                let rounding = UInt32(0x7FFF) + ((bits >> 16) & 1)
                bytes.append(UInt16(truncatingIfNeeded: (bits + rounding) >> 16))
            }
            let rounded = bytes.dropFirst(3).map { Float(bitPattern: UInt32($0) << 16) }
            return (bytes, rounded)
        }
        let forget = projection(87)
        let gain = projection(88)
        let forgetBuffer = try XCTUnwrap(device.makeBuffer(
            bytes: forget.bytes, length: forget.bytes.count * MemoryLayout<UInt16>.stride,
            options: .storageModeShared
        ))
        let gainBuffer = try XCTUnwrap(device.makeBuffer(
            bytes: gain.bytes, length: gain.bytes.count * MemoryLayout<UInt16>.stride,
            options: .storageModeShared
        ))
        let currentBuffer = try buffer(device, current)
        let messageBuffer = try buffer(device, message)
        let gateBuffer = try buffer(device, gate)
        let widthBuffer = try buffer(device, [UInt32(width)])
        let rankBuffer = try buffer(device, [UInt32(rank)])
        let pad = UInt64(3 * MemoryLayout<UInt16>.stride)
        let forgetOffsetBuffer = try buffer(device, [pad])
        let gainOffsetBuffer = try buffer(device, [pad])
        try run("inkling_gate_apply_f32", threads: (width, 1, 1), threadgroup: (64, 1, 1)) { encoder in
            encoder.setBuffer(currentBuffer, offset: 0, index: 0)
            encoder.setBuffer(messageBuffer, offset: 0, index: 1)
            encoder.setBuffer(gateBuffer, offset: 0, index: 2)
            encoder.setBuffer(forgetBuffer, offset: 0, index: 3)
            encoder.setBuffer(gainBuffer, offset: 0, index: 4)
            // The production shape: `current` is also the destination.
            encoder.setBuffer(currentBuffer, offset: 0, index: 5)
            encoder.setBuffer(widthBuffer, offset: 0, index: 6)
            encoder.setBuffer(rankBuffer, offset: 0, index: 7)
            encoder.setBuffer(forgetOffsetBuffer, offset: 0, index: 8)
            encoder.setBuffer(gainOffsetBuffer, offset: 0, index: 9)
        }
        let actual = read(currentBuffer, width)
        let expected = Inkling2Math.messageGate(
            current: current, message: message,
            forget: Inkling2Math.linear(forget.rounded, gate, rows: width),
            gain: Inkling2Math.linear(gain.rounded, gate, rows: width)
        )
        let scale = expected.reduce(Float(0)) { max($0, abs($1)) }
        let worst = zip(actual, expected).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        print(
            String(
                format: "\u{1F50E} [inkling2 device] gate apply at %d x %d: %.2e relative, in place",
                width, rank, worst / scale
            )
        )
        XCTAssertGreaterThan(scale, 0, "the fixture must not be all zeros")
        XCTAssertLessThanOrEqual(worst / scale, 1e-4, "the gate's apply")
        // In place means every element moved: a buffer bound at the wrong index
        // (the output aliasing `message`) would leave half the row unchanged.
        XCTAssertGreaterThan(
            zip(actual, current).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }, 1e-3,
            "the apply must change the row it writes"
        )
    }

    func testTheGateInputJoinsTwoNormsAtTheirOwnOffsets() throws {
        let (device, _, _) = try environment()
        let width = 2_304
        let current = values(width, seed: 74)
        let message = values(width, seed: 75).map { $0 * 3 }
        let currentBuffer = try buffer(device, current)
        let messageBuffer = try buffer(device, message)
        let joinedBuffer = try buffer(device, [Float](repeating: 0, count: 2 * width))
        let widthBuffer = try buffer(device, [UInt32(width)])
        let epsBuffer = try buffer(device, [Float(1e-6)])
        try run("inkling_rmsnorm_no_gain_f32", threads: (1, 1, 1), threadgroup: (128, 1, 1),
                threadgroupMemory: 32 * MemoryLayout<Float>.stride, byThreadgroup: true) { encoder in
            encoder.setBuffer(currentBuffer, offset: 0, index: 0)
            encoder.setBuffer(joinedBuffer, offset: 0, index: 1)
            encoder.setBuffer(widthBuffer, offset: 0, index: 2)
            encoder.setBuffer(epsBuffer, offset: 0, index: 3)
        }
        try run("inkling_rmsnorm_no_gain_f32", threads: (1, 1, 1), threadgroup: (128, 1, 1),
                threadgroupMemory: 32 * MemoryLayout<Float>.stride, byThreadgroup: true) { encoder in
            encoder.setBuffer(messageBuffer, offset: 0, index: 0)
            encoder.setBuffer(joinedBuffer, offset: width * MemoryLayout<Float>.stride, index: 1)
            encoder.setBuffer(widthBuffer, offset: 0, index: 2)
            encoder.setBuffer(epsBuffer, offset: 0, index: 3)
        }
        let actual = read(joinedBuffer, 2 * width)
        let expectedCurrent = Inkling2Math.rmsNorm(current, eps: 1e-6)
        let expectedMessage = Inkling2Math.rmsNorm(message, eps: 1e-6)
        for index in 0..<width {
            XCTAssertEqual(actual[index], expectedCurrent[index], accuracy: 2e-5, "current \(index)")
            XCTAssertEqual(
                actual[width + index], expectedMessage[index], accuracy: 2e-5, "message \(index)"
            )
        }
        // And the two halves are not the same vector: a write that landed both
        // rows at offset 0 would leave the second one holding the first.
        XCTAssertNotEqual(actual[width], actual[0])
    }

    // MARK: Mixture pieces

    /// The router's in-place sigmoid against `Inkling2Math.sigmoid`, at a width
    /// that is not a multiple of the threadgroup so the tail runs.
    func testTheSigmoidInPlaceMatchesTheHostRule() throws {
        let (device, _, _) = try environment()
        let count = 69
        let input = values(count, seed: 17).map { $0 * 6 }
        let inputBuffer = try buffer(device, input)
        let countBuffer = try buffer(device, [UInt32(count)])
        try run("inkling_sigmoid_inplace_f32", threads: (count, 1, 1), threadgroup: (32, 1, 1)) { encoder in
            encoder.setBuffer(inputBuffer, offset: 0, index: 0)
            encoder.setBuffer(countBuffer, offset: 0, index: 1)
        }
        let actual = read(inputBuffer, count)
        for index in 0..<count {
            XCTAssertEqual(actual[index], Inkling2Math.sigmoid(input[index]), accuracy: 1e-6, "element \(index)")
        }
    }

    /// The weighted accumulate against its definition, at a width with a tail.
    func testTheWeightedAccumulateMatchesTheHostRule() throws {
        let (device, _, _) = try environment()
        let count = 37
        let accumulator = values(count, seed: 18)
        let source = values(count, seed: 19)
        let weight: Float = -2.25
        let accumulatorBuffer = try buffer(device, accumulator)
        let sourceBuffer = try buffer(device, source)
        let weightBuffer = try buffer(device, [weight])
        let countBuffer = try buffer(device, [UInt32(count)])
        try run("inkling_weighted_accumulate_f32", threads: (count, 1, 1), threadgroup: (32, 1, 1)) { encoder in
            encoder.setBuffer(accumulatorBuffer, offset: 0, index: 0)
            encoder.setBuffer(sourceBuffer, offset: 0, index: 1)
            encoder.setBuffer(weightBuffer, offset: 0, index: 2)
            encoder.setBuffer(countBuffer, offset: 0, index: 3)
        }
        let actual = read(accumulatorBuffer, count)
        for index in 0..<count {
            XCTAssertEqual(
                actual[index], accumulator[index] + weight * source[index], accuracy: 1e-6, "element \(index)"
            )
        }
    }

    /// The interleaved SwiGLU against `Inkling2Math.softcappedSwiGLU`, on a
    /// buffer laid out gate/up PAIRS -- the checkpoint's fused bank order, which
    /// the half-buffer kernel reads as two halves.
    func testTheInterleavedSwiGLUMatchesTheHostRule() throws {
        let (device, _, _) = try environment()
        let intermediate = 33
        var gateUp = [Float](repeating: 0, count: intermediate * 2)
        let gateValues = values(intermediate, seed: 20).map { $0 * 12 }
        let upValues = values(intermediate, seed: 21).map { $0 * 30 }
        for index in 0..<intermediate {
            gateUp[2 * index] = gateValues[index]
            gateUp[2 * index + 1] = upValues[index]
        }
        let gateUpBuffer = try buffer(device, gateUp)
        let outputBuffer = try buffer(device, [Float](repeating: 0, count: intermediate))
        let intermediateBuffer = try buffer(device, [UInt32(intermediate)])
        let gateCapBuffer = try buffer(device, [Float(4)])
        let upCapBuffer = try buffer(device, [Float(25)])
        try run("inkling_softcapped_swiglu_interleaved_f32", threads: (intermediate, 1, 1), threadgroup: (64, 1, 1)) { encoder in
            encoder.setBuffer(gateUpBuffer, offset: 0, index: 0)
            encoder.setBuffer(outputBuffer, offset: 0, index: 1)
            encoder.setBuffer(intermediateBuffer, offset: 0, index: 2)
            encoder.setBuffer(gateCapBuffer, offset: 0, index: 3)
            encoder.setBuffer(upCapBuffer, offset: 0, index: 4)
        }
        let actual = read(outputBuffer, intermediate)
        for index in 0..<intermediate {
            let expected = Inkling2Math.softcappedSwiGLU(
                gate: gateValues[index], up: upValues[index], gateSoftcap: 4, upSoftcap: 25
            )
            XCTAssertEqual(actual[index], expected, accuracy: 1e-4, "element \(index)")
        }
        // The layout is what separates this from the half-buffer kernel: a pair
        // read as two halves would mix gate 0 with up of a different index.
        XCTAssertNotEqual(
            actual[0],
            Inkling2Math.softcappedSwiGLU(
                gate: gateUp[0], up: gateUp[intermediate], gateSoftcap: 4, upSoftcap: 25
            ),
            accuracy: 1e-6,
            "the fixture must distinguish pair order from half order"
        )
    }

    // MARK: The batched front

    /// The block's Q/K/V projections are the walk's, position by position, on
    /// the real checkpoint: eight contiguous slots through one submission must
    /// equal eight single-slot submissions through the same entry point.
    ///
    /// This is the first stage that actually batches, so it is where a slot
    /// indexing bug would first be possible: a kernel that read slot 0 eight
    /// times, or a projection whose input stride was the dimension rather than
    /// the block's slot count, would still produce plausible numbers.
    func testTheBatchedQKVProjectionIsEightSingleOnes() throws {
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let summary = try inkling2MetalReadySummary(try engine.getSummary())
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        var shardBuffers: [UInt32: MTLBuffer] = [:]
        shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(config: config, catalog: catalog, shardBuffers: shardBuffers)
        let reference = try Inkling2CPUForward(config: config, weights: source)
        let deviceWeights = Inkling2DeviceWeights(config: config, catalog: catalog, shardBuffers: shardBuffers)
        let metal = try Inkling2MetalForward(
            device: device, library: library, queue: queue, weights: deviceWeights, host: reference
        )

        let layer = 0
        let isFull = !config.isLocalLayer(layer)
        let heads = isFull ? config.numAttentionHeads : config.swaNumAttentionHeads
        let kvHeads = isFull ? config.numKeyValueHeads : config.swaNumKeyValueHeads
        let headDim = isFull ? config.headDim : config.swaHeadDim
        let hidden = config.hiddenSize
        let slots = 8

        // Eight DISTINCT input rows, so a kernel that re-read slot 0 fails.
        let queryRows = (0..<slots).flatMap { slot in values(hidden, seed: 70 + slot) }
        let keyRows = (0..<slots).flatMap { slot in values(hidden, seed: 90 + slot) }
        let valueRows = (0..<slots).flatMap { slot in values(hidden, seed: 110 + slot) }
        let queryInput = try buffer(device, queryRows)
        let keyInput = try buffer(device, keyRows)
        let valueInput = try buffer(device, valueRows)
        func makeBlock(_ width: Int) -> MTLBuffer {
            device.makeBuffer(length: slots * width * 4, options: .storageModeShared)!
        }
        let queryBlock = makeBlock(heads * headDim)
        let keyBlock = makeBlock(kvHeads * headDim)
        let valueBlock = makeBlock(kvHeads * headDim)
        // The batched submission under test: one encoder, three projections,
        // eight slots.
        try metal.encodeBlockQKV(
            layer: layer, queryInput: queryInput, keyInput: keyInput, valueInput: valueInput,
            query: queryBlock, key: keyBlock, value: valueBlock, slots: slots
        )

        // The same eight slots, one at a time: each slot's row goes into slot 0
        // of a block-sized buffer (the kernel reads all eight rows
        // unconditionally, so a one-row buffer is an out-of-bounds read that
        // never completes) and each projection gets its OWN output buffer --
        // sharing one would let the last projection overwrite the others.
        func singles(
            _ rows: [Float], _ width: Int, _ outputWidth: Int
        ) throws -> (q: [[Float]], k: [[Float]], v: [[Float]]) {
            var q: [[Float]] = [], k: [[Float]] = [], v: [[Float]] = []
            for slot in 0..<slots {
                var padded = [Float](repeating: 0, count: slots * width)
                padded.replaceSubrange(
                    0..<width, with: rows[(slot * width)..<((slot + 1) * width)]
                )
                let one = try buffer(device, padded)
                func makeOutput() -> MTLBuffer {
                    device.makeBuffer(length: slots * outputWidth * 4, options: .storageModeShared)!
                }
                let qOut = makeOutput(), kOut = makeOutput(), vOut = makeOutput()
                try metal.encodeBlockQKV(
                    layer: layer, queryInput: one, keyInput: one, valueInput: one,
                    query: qOut, key: kOut, value: vOut, slots: slots
                )
                q.append(Array(read(qOut, slots * outputWidth)[0..<outputWidth]))
                k.append(Array(read(kOut, slots * outputWidth)[0..<outputWidth]))
                v.append(Array(read(vOut, slots * outputWidth)[0..<outputWidth]))
            }
            return (q, k, v)
        }
        func compare(_ label: String, _ block: MTLBuffer, _ walked: [[Float]], _ width: Int) {
            let batched = read(block, slots * width)
            var worst: Float = 0, scale: Float = 0
            for slot in 0..<slots {
                for index in 0..<width {
                    let mine = batched[slot * width + index]
                    let theirs = walked[slot][index]
                    worst = max(worst, abs(mine - theirs))
                    scale = max(scale, abs(theirs))
                }
            }
            print("🔎 [inkling2 device] batched QKV: \(label) \(worst / scale) relative over \(slots) slots")
            XCTAssertLessThanOrEqual(worst / scale, 1e-5, "\(label): the batched form against eight single ones")
        }
        let querySingles = try singles(queryRows, hidden, heads * headDim)
        let keySingles = try singles(keyRows, hidden, kvHeads * headDim)
        let valueSingles = try singles(valueRows, hidden, kvHeads * headDim)
        compare("Q", queryBlock, querySingles.q, heads * headDim)
        compare("K", keyBlock, keySingles.k, kvHeads * headDim)
        compare("V", valueBlock, valueSingles.v, kvHeads * headDim)
        withExtendedLifetime(engine) {}
    }

    // MARK: The MLP half

    /// The batched projection entry: eight contiguous position rows through
    /// `gemv` are the same numbers eight single-position dispatches give, and a
    /// block wider than the kernel reads is refused instead of silently
    /// truncated to its first eight.
    ///
    /// This is the seam the batched prefill will call, and the reason it is a
    /// kernel case rather than a graph one: the graph still drives positions one
    /// at a time, so nothing else can compare the two forms on the same bytes.
    func testTheBatchedProjectionIsEightSingleOnesAndRefusesMore() throws {
        let (device, library, queue) = try environment()
        let config = try Inkling2Config.decode(jsonData: Data(Inkling2ConfigTests.smallJSON.utf8))
        let outDim = 12, inDim = config.hiddenSize
        let weights: [Float] = (0..<(outDim * inDim)).map { index in
            Float((index % 19) - 9) / 8
        }
        let halves = weights.map { UInt16(truncatingIfNeeded: $0.bitPattern >> 16) }
        let weightBytes = halves.withUnsafeBytes { raw in
            device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)!
        }
        let name = "model.llm.layers.0.attn.wq_du.weight"
        let catalog = Inkling2WeightCatalog(
            mainFile: [Inkling2TensorRef(
                name: name, dtype: "BF16", shape: [outDim, inDim], shardIndex: 0, byteOffset: 0
            )],
            layerCount: config.numHiddenLayers
        )
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: [0: weightBytes]
        )
        let hostSource = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: [0: weightBytes]
        )
        let host = try Inkling2CPUForward(config: config, weights: hostSource)
        let metal = try Inkling2MetalForward(
            device: device, library: library, queue: queue, weights: deviceWeights, host: host
        )

        let positions = 8
        let input: [Float] = (0..<(positions * inDim)).map { index in
            Float((index % 13) - 6) / 8
        }
        let inputBuffer = try buffer(device, input)
        let batchedOutput = try XCTUnwrap(
            device.makeBuffer(length: positions * outDim * 4, options: .storageModeShared)
        )
        let singleOutput = try XCTUnwrap(
            device.makeBuffer(length: positions * outDim * 4, options: .storageModeShared)
        )
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
        try metal.gemv(
            encoder: encoder, weight: weightBytes, weightOffset: 0,
            input: inputBuffer, inputOffset: 0,
            output: batchedOutput, outputOffset: 0,
            rows: outDim, columns: inDim, positions: positions,
            arena: Inkling2ScalarArena(device: device)
        )
        encoder.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        XCTAssertNil(commandBuffer.error)

        // The same eight positions, one at a time, through the one-row form.
        let singleBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        let singleEncoder = try XCTUnwrap(singleBuffer.makeComputeCommandEncoder())
        let singleArena = Inkling2ScalarArena(device: device)
        for position in 0..<positions {
            try metal.gemv(
                encoder: singleEncoder, weight: weightBytes, weightOffset: 0,
                input: inputBuffer, inputOffset: position * inDim * 4,
                output: singleOutput, outputOffset: position * outDim * 4,
                rows: outDim, columns: inDim, positions: 1, arena: singleArena
            )
        }
        singleEncoder.endEncoding()
        singleBuffer.commit()
        singleBuffer.waitUntilCompleted()
        XCTAssertNil(singleBuffer.error)

        let batched = batchedOutput.contents().bindMemory(to: Float.self, capacity: positions * outDim)
        let single = singleOutput.contents().bindMemory(to: Float.self, capacity: positions * outDim)
        var worst: Float = 0, scale: Float = 0
        for index in 0..<(positions * outDim) {
            worst = max(worst, abs(batched[index] - single[index]))
            scale = max(scale, abs(single[index]))
        }
        print("🔎 [inkling2 device] batched projection: \(worst / scale) relative over \(positions) positions")
        XCTAssertLessThanOrEqual(worst / scale, 1e-5, "eight positions against eight single ones")

        // A block wider than the kernel reads is refused, by name, rather than
        // silently running its first eight rows.
        let refusalBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        let refusalEncoder = try XCTUnwrap(refusalBuffer.makeComputeCommandEncoder())
        XCTAssertThrowsError(
            try metal.gemv(
                encoder: refusalEncoder, weight: weightBytes, weightOffset: 0,
                input: inputBuffer, inputOffset: 0,
                output: batchedOutput, outputOffset: 0,
                rows: outDim, columns: inDim, positions: 9,
                arena: Inkling2ScalarArena(device: device)
            )
        ) { error in
            XCTAssertTrue("\(error)".contains("one to eight positions"), "\(error)")
        }
        refusalEncoder.endEncoding()
    }

    /// The mixture's binding guard, priced on buffers rather than on the slices
    /// an expert reads.
    ///
    /// The failure it exists for is SILENT: on a 16 GB M1 Pro, binding a layer's
    /// w13 weight segment (9.28 GB) and its scale segment (9.21 GB) in one
    /// dispatch returns zeros for every row, with no command-buffer error and no
    /// validation warning. So the rule is pinned here without a model: every
    /// distinct buffer counts WHOLE, a buffer repeated across eight experts
    /// counts once, and a total past the budget is refused with every segment
    /// named.
    func testAMixtureBindingIsPricedPerBufferAndRefusedByItsSegments() throws {
        let (device, _, _) = try environment()
        let bank = try XCTUnwrap(device.makeBuffer(length: 3 << 20, options: .storageModeShared))
        let scales = try XCTUnwrap(device.makeBuffer(length: 1 << 20, options: .storageModeShared))
        let down = try XCTUnwrap(device.makeBuffer(length: 2 << 20, options: .storageModeShared))

        var binding = Inkling2MixtureBinding()
        // Eight routed experts over one layer's two segments: the price is the
        // segments', not eight times the expert slice.
        for _ in 0..<8 {
            binding.add(bank, label: "the w13 bank of layer 0")
            binding.add(scales, label: "the w13 scales of layer 0")
        }
        XCTAssertEqual(binding.segments.count, 2, "one bank and one scale segment, not eight")
        XCTAssertEqual(binding.bytes, UInt64(4 << 20))
        binding.add(down, label: "the w2 bank of layer 0")
        XCTAssertEqual(binding.segments.count, 3)
        XCTAssertEqual(binding.bytes, UInt64(6 << 20))

        // Under the budget: nothing to say.
        XCTAssertNoThrow(try binding.refuse(over: 1 << 30))
        // Over it: a refusal that names the segments and both totals, so the
        // message says WHICH binding was too large rather than only that one was.
        XCTAssertThrowsError(try binding.refuse(over: UInt64(4 << 20))) { error in
            let message = "\(error)"
            XCTAssertTrue(message.contains("the w13 bank of layer 0"), message)
            XCTAssertTrue(message.contains("the w13 scales of layer 0"), message)
            XCTAssertTrue(message.contains("the w2 bank of layer 0"), message)
            XCTAssertTrue(message.contains("6.00 MB"), message)
            XCTAssertTrue(message.contains("4.00 MB"), message)
            XCTAssertTrue(message.contains("returns zeros"), message)
        }
    }

    /// The dense stages bind segments too, and a refusal has to say WHICH stage
    /// was refused: a head that silently returned zeros and a mixture that did
    /// would read identically in a log.
    ///
    /// The default subject is the mixture's, so every existing call site's
    /// message is unchanged; a dense stage passes its own subject and a remedy
    /// that does not promise an arena it does not have.
    func testADenseStageBindingNamesItsStageAndItsSegments() throws {
        let (device, _, _) = try environment()
        let gateWeight = try XCTUnwrap(device.makeBuffer(length: 5 << 20, options: .storageModeShared))
        let downWeight = try XCTUnwrap(device.makeBuffer(length: 3 << 20, options: .storageModeShared))
        var binding = Inkling2MixtureBinding()
        binding.add(gateWeight, label: "the attnGate weight")
        binding.add(downWeight, label: "the attnWoUd weight")

        XCTAssertThrowsError(try binding.refuse(over: 4 << 20)) { error in
            XCTAssertTrue("\(error)".contains("the expert mixture would bind"), "\(error)")
            XCTAssertTrue("\(error)".contains("expert arena"), "\(error)")
        }
        XCTAssertThrowsError(
            try binding.refuse(
                over: 4 << 20,
                subject: "the attention tail stage",
                remedy: "a dense stage can only run if the checkpoint's segments are closed "
                    + "below this ceiling"
            )
        ) { error in
            let message = "\(error)"
            XCTAssertTrue(message.contains("the attention tail stage would bind"), message)
            XCTAssertTrue(message.contains("the attnGate weight"), message)
            XCTAssertTrue(message.contains("the attnWoUd weight"), message)
            XCTAssertTrue(message.contains("8.00 MB"), message)
            XCTAssertTrue(message.contains("returns zeros"), message)
            // A stage with no mixture in it is not offered a mixture's remedy.
            XCTAssertFalse(message.contains("expert arena"), message)
            XCTAssertTrue(message.contains("segments are closed"), message)
        }
        XCTAssertNoThrow(
            try binding.refuse(over: 9 << 20, subject: "the attention tail stage")
        )
    }

    /// The unembedding, device against host: the last stage an engine TURN runs
    /// on the GPU, and the one that decides a greedy token.
    ///
    /// Pinned because a turn's opening diverged from the reference HERE. The
    /// runner (host head) reproduces the reference's FP32 opening
    /// `[200001, 200008, 371, 150409, 171960, ...]`; the engine, which installs
    /// the device head, picks `159306` at index 4 -- which is exactly the token
    /// the reference's own BF16 run picks there, i.e. a near tie. So the bar has
    /// to separate "rounding at a tie" from a wrong reduction: a head that
    /// accumulated the row differently would move many rows by far more.
    func testTheHeadMatchesTheHostUnembedding() throws {
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let summary = try inkling2MetalReadySummary(try engine.getSummary())
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        var shardBuffers: [UInt32: MTLBuffer] = [:]
        shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let weights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let host = try Inkling2CPUForward(
            config: config,
            weights: Inkling2SnapshotWeights(
                config: config, catalog: catalog, shardBuffers: shardBuffers
            )
        )
        let metal = try Inkling2MetalForward(
            device: device, library: library, queue: queue, weights: weights, host: host
        )
        let workspace = try Inkling2DeviceWorkspace(device: device, config: config)
        let row = values(config.hiddenSize, seed: 91)

        let deviceLogits = try metal.headLogits(hidden: row, workspace: workspace)
        let hostLogits = try host.weights.logits(
            row, rows: config.unpaddedVocabSize, hiddenSize: config.hiddenSize
        )
        XCTAssertEqual(deviceLogits.count, hostLogits.count)
        var worst: Float = 0
        var scale: Float = 0
        for index in 0..<hostLogits.count {
            worst = max(worst, abs(deviceLogits[index] - hostLogits[index]))
            scale = max(scale, abs(hostLogits[index]))
        }
        let relative = scale > 0 ? worst / scale : worst
        print("🔎 [inkling2 device] head: \(relative) relative against the host unembedding")
        // The largest-magnitude logit's own reduction: the comparison is of a
        // whole GEMV, so a per-element 1e-6 is what a different accumulation
        // order costs at these widths.
        XCTAssertLessThanOrEqual(relative, 1e-4, "the device head against the host unembedding")
        // And the ARGMAX, which is what a greedy turn actually spends the head
        // on: the same row, the same answer.
        XCTAssertEqual(
            deviceLogits.indices.max { deviceLogits[$0] < deviceLogits[$1] },
            hostLogits.indices.max { hostLogits[$0] < hostLogits[$1] },
            "the device head argues for a different token"
        )
        withExtendedLifetime(engine) {}
    }

    /// What one mixture BINDS, per layer, on the published checkpoint: the
    /// measurement the guard's budget is drawn against.
    ///
    /// The price is the segments, charged WHOLE. An expert's bank slice is
    /// 4.27 MB; the buffer it lives in is whatever the segmenter closed, and on
    /// this 16 GB machine layer 0's bank and its scales land in two segments of
    /// ~9 GB each. Printed for the layers either side of the quantization
    /// boundary (the NVFP4 head and the MXFP8 tail); it asserts only the layout
    /// split the plan declares, because the sizes are the segmenter's answer for
    /// ONE machine and the printout is the point.
    func testWhatAMixtureBindsPerLayerOnThePublishedCheckpoint() throws {
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, _, _) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let summary = try inkling2MetalReadySummary(try engine.getSummary())
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        var shardBuffers: [UInt32: MTLBuffer] = [:]
        shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let weights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let budget = UInt64(device.recommendedMaxWorkingSetSize)
        let layers = [0, 9, config.numHiddenLayers - 5, config.numHiddenLayers - 1]
        for layer in layers {
            let layout = Inkling2MemoryPlan.expertLayout(forLayer: layer, config: config)
            var binding = Inkling2MixtureBinding()
            for expert in 0..<config.numExpertsPerToken {
                let gateUp = try weights.expertBank(.expertW13, layer: layer, expert: expert)
                let down = try weights.expertBank(.expertW2, layer: layer, expert: expert)
                binding.add(gateUp.buffer, label: "the w13 bank of layer \(layer)")
                binding.add(gateUp.scaleBuffer, label: "the w13 scales of layer \(layer)")
                binding.add(down.buffer, label: "the w2 bank of layer \(layer)")
                binding.add(down.scaleBuffer, label: "the w2 scales of layer \(layer)")
            }
            let verdict = binding.bytes > budget ? "REFUSED" : "under the line"
            print(
                "\u{1F50E} [inkling2 binding] layer \(layer) (\(layout)): "
                    + "\(binding.segments.count) segment(s), "
                    + "\(Inkling2MixtureBinding.describe(binding.bytes)) vs a "
                    + "\(Inkling2MixtureBinding.describe(budget)) budget -> \(verdict)"
            )
            for segment in binding.segments {
                print("\u{1F50E} [inkling2 binding]     \(segment.label): \(segment.bytes) bytes")
            }
        }
        // The published split: every layer before the last four is NVFP4, which
        // is what the arena takes its geometry from.
        XCTAssertEqual(
            Inkling2MemoryPlan.expertLayout(forLayer: 0, config: config), .nvfp4
        )
        XCTAssertEqual(
            Inkling2MemoryPlan.expertLayout(
                forLayer: config.numHiddenLayers - 1, config: config
            ), .mxfp8
        )
        withExtendedLifetime(engine) {}
    }

    /// What the DENSE stages bind, per layer, on the published checkpoint: the
    /// mixture's measurement repeated for the four command buffers that bind a
    /// projection segment apiece.
    ///
    /// The mixture guard exists because it was measured failing here; this one
    /// exists because the same segmentation applies to a projection. Printed for
    /// the layers either side of the quantization boundary and asserted on every
    /// layer, because the assertion is the contract -- a turn runs these three
    /// stages on all 24 -- and the printout is what says how close the device is
    /// to its ceiling on one machine.
    func testWhatTheDenseStagesBindPerLayerOnThePublishedCheckpoint() throws {
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let summary = try inkling2MetalReadySummary(try engine.getSummary())
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        var shardBuffers: [UInt32: MTLBuffer] = [:]
        shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let host = try Inkling2CPUForward(config: config, weights: source)
        let weights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let metal = try Inkling2MetalForward(
            device: device, library: library, queue: queue, weights: weights, host: host
        )
        let budget = metal.mixtureBindingBudget
        let notable = [0, 9, config.numHiddenLayers - 5, config.numHiddenLayers - 1]
        let stages: [(name: String, roles: [Inkling2TensorRole])] = [
            ("attention front", [.attnWqDu, .attnWkDv, .attnWvDv]),
            ("attention tail", [.attnGate, .attnWoUd]),
            ("mlp front", [.mlpNorm, .routerWeight, .routerBias]),
        ]
        for layer in 0..<config.numHiddenLayers {
            for stage in stages {
                var binding = Inkling2MixtureBinding()
                for role in stage.roles {
                    let tensor = try weights.tensor(role, layer: layer)
                    binding.add(tensor.buffer, label: "the \(role.rawValue) weight")
                }
                XCTAssertLessThanOrEqual(
                    binding.bytes, budget,
                    "layer \(layer) \(stage.name) binds past the device ceiling"
                )
                // The stage's own guard, i.e. the code a turn runs, resolves the
                // same roles and lets this layer through.
                XCTAssertNoThrow(
                    try metal.guardDenseBinding(stage.name, roles: stage.roles, layer: layer)
                )
                guard notable.contains(layer) else { continue }
                print(
                    "\u{1F50E} [inkling2 binding] layer \(layer) \(stage.name): "
                        + "\(binding.segments.count) segment(s), "
                        + "\(Inkling2MixtureBinding.describe(binding.bytes)) vs a "
                        + "\(Inkling2MixtureBinding.describe(budget)) budget"
                )
                for segment in binding.segments {
                    print("\u{1F50E} [inkling2 binding]     \(segment.label): \(segment.bytes) bytes")
                }
            }
        }
        let head = try weights.tensor(.lmHead, layer: nil)
        let headBytes = UInt64(head.buffer.length)
        print(
            "\u{1F50E} [inkling2 binding] head: 1 segment, "
                + "\(Inkling2MixtureBinding.describe(headBytes)) vs a "
                + "\(Inkling2MixtureBinding.describe(budget)) budget"
        )
        XCTAssertLessThanOrEqual(headBytes, budget, "the head's own segment is past the ceiling")
        XCTAssertNoThrow(try metal.guardDenseBinding("head", roles: [.lmHead], layer: nil))
        withExtendedLifetime(engine) {}
    }

    /// The MLP half against the host graph's own stages, on the real
    /// checkpoint: the block read and the message gate stay on the host, so the
    /// comparison covers the norm, the router and its selection, and the expert
    /// mixture through to the post-MLP convolution and the residual add.
    func testTheDeviceMLPHalfMatchesTheHost() throws {
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        // The raw summary is kept because the arena's `pread` needs FILE offsets
        // and segmentation rewrote the tensor offsets to be segment-relative.
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        var shardBuffers: [UInt32: MTLBuffer] = [:]
        shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(config: config, catalog: catalog, shardBuffers: shardBuffers)
        let oracle = try Inkling2CPUForward(config: config, weights: source)
        let reference = try Inkling2CPUForward(config: config, weights: source)
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let metal = try Inkling2MetalForward(
            device: device, library: library, queue: queue, weights: deviceWeights, host: reference
        )
        let workspace = try Inkling2DeviceWorkspace(device: device, config: config)

        // The mixture's mmap path binds the layer's fused bank and its scales as
        // two WHOLE segment buffers, and on a device that cannot wire both the
        // dispatch returns zeros with no error at all. A resident arena binds one
        // slot instead, so the parity this test exists for is reachable here on a
        // 16 GB machine -- through the arena -- rather than skipped. The arena's
        // own exactness is pinned by
        // `testAPublishedBankFillsItsSlotWithTheBanksOwnBytes`; what this test
        // adds is the whole half, stage by stage.
        let layerZero = try deviceWeights.expertBank(.expertW13, layer: 0, expert: 0)
        let layerZeroDown = try deviceWeights.expertBank(.expertW2, layer: 0, expert: 0)
        var bankPair = Inkling2MixtureBinding()
        bankPair.add(layerZero.buffer, label: "the w13 bank of layer 0")
        bankPair.add(layerZero.scaleBuffer, label: "the w13 scales of layer 0")
        bankPair.add(layerZeroDown.buffer, label: "the w2 bank of layer 0")
        bankPair.add(layerZeroDown.scaleBuffer, label: "the w2 scales of layer 0")
        let budget = metal.mixtureBindingBudget
        print(
            "🔎 [inkling2 device] the layer 0 mixture binds "
                + "\(Inkling2MixtureBinding.describe(bankPair.bytes)) against a "
                + "\(Inkling2MixtureBinding.describe(budget)) budget"
        )
        if bankPair.bytes > budget {
            // The contract on this machine: the mmap pair is refused by name.
            XCTAssertThrowsError(try bankPair.refuse(over: budget)) { error in
                XCTAssertTrue("\(error)".contains("returns zeros"), "\(error)")
            }
        } else {
            XCTAssertNoThrow(try bankPair.refuse(over: budget))
        }
        // The arenas a TURN installs, through the app's own path.
        let arenaLine = try inkling2InstallExpertArenas(
            executor: metal, weights: deviceWeights, summary: summary, snapshot: snapshot,
            config: config, catalog: catalog, positions: 8
        )
        XCTAssertFalse(arenaLine.contains("no arena"), arenaLine)
        var arenaCount = 0
        for installed in metal.expertArenas { arenaCount += installed.arena.capacity }
        XCTAssertGreaterThan(arenaCount, config.numExpertsPerToken, "an arena that holds one mixture")
        print("🔎 [inkling2 device] arenas:\(arenaLine)")
        addTeardownBlock { metal.removeExpertArena() }

        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let ids = try tokenizer.encode(text: "Hi there")
        for (position, id) in ids.enumerated() {
            _ = try oracle.forwardToken(token: UInt32(id), position: position)
            _ = try reference.forwardToken(token: UInt32(id), position: position)
        }
        let position = ids.count
        let layer = 0
        let hiddenWidth = config.hiddenSize
        let residual = values(hiddenWidth, seed: 61)
        // A stack with two entries, so the block read is not a single-row read.
        let blockStates = [values(hiddenWidth, seed: 62), values(hiddenWidth, seed: 63)]

        // The host's own visit, captured stage by stage: the oracle runs FIRST
        // and its `mlp_input` is what the device half is fed, because the read
        // is the host's (it mutates the stack and the message state).
        var oracleStages: [String: [Float]] = [:]
        oracle.onInternal = { _, name, value in oracleStages[name] = value }
        var stack = blockStates
        let visitOutput = try oracle.runVisit(
            layer: layer, pass: 0, hidden: residual, blockStates: &stack, messages: nil, position: position
        ).output
        let mlpInput = try XCTUnwrap(oracleStages["mlp_input"], "the host captured no MLP input")
        // Not the visit's INPUT: at a block boundary the host adds back only the
        // post-attention value, and the read's stack carries the input. The two
        // are different vectors, and the half takes the add's one.
        let residualToAdd = try XCTUnwrap(oracleStages["residual"], "the host captured no residual")

        // The device half drives the reference's visit state (it advances the
        // convolution history itself), which the oracle never touched.
        let actual = try metal.mlpHalf(
            layer: layer, state: reference.states[0],
            front: .host(mlpInput: mlpInput, residual: residualToAdd),
            workspace: workspace
        )

        // The host's own tail, appended to its captured mixture, is the value
        // the half returns: `runVisit`'s output is residual + convolved
        // mixture, and so is the half's.
        let scale = visitOutput.reduce(Float(0)) { max($0, abs($1)) }
        let worst = zip(actual, visitOutput).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        print("🔎 [inkling2 device] mlp half: \(worst / scale) relative against the visit output")
        XCTAssertLessThanOrEqual(worst / scale, 3e-3, "the device MLP half against the host graph")

        // The named stages the half gets wrong first, in order.
        func stageError(_ name: String, _ mine: [Float], _ reference: [Float]) -> String {
            guard !reference.isEmpty else { return "\(name): no reference" }
            let stageScale = reference.reduce(Float(0)) { max($0, abs($1)) }
            let delta = zip(mine, reference).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
            return String(format: "%@:%.2e", name, stageScale > 0 ? delta / stageScale : delta)
        }
        let topK = config.numExpertsPerToken
        // The norm's output is the router's only input, so it is compared
        // FIRST when the selection diverges: a wrong norm moves every score.
        let kernelMixtureInput = Inkling2Math.rmsNorm(
            oracleStages["mlp_input"] ?? [], gain: try source.matrix(.mlpNorm, layer: layer),
            eps: config.rmsNormEps
        )
        let stageRows: [String] = [
            stageError("norm", metal.readBack(workspace.attentionInput, count: hiddenWidth), kernelMixtureInput),
            stageError("route_scores", metal.readBack(workspace.routerScores, count: config.numRoutedExperts),
                       oracleStages["route_scores"] ?? []),
            stageError("route_indices", metal.readBackIndices(workspace.routeIndices, count: topK).map(Float.init),
                       oracleStages["route_indices"] ?? []),
            stageError("route_weights", metal.readBack(workspace.routeWeights, count: topK),
                       oracleStages["route_weights"] ?? []),
            stageError("mixture", metal.readBack(workspace.residualAccumulator, count: hiddenWidth),
                       oracleStages["mixtureOut"] ?? []),
            stageError("postMlpConv", metal.readBack(workspace.hidden, count: hiddenWidth),
                       oracleStages["postMlpConv"] ?? [])
        ]
        print("🔎 [inkling2 device] mlp stages: " + stageRows.joined(separator: " "))

        // The mixture alone is asserted, not just printed. Its eight expert
        // slices are encoded into ONE command buffer, so the route order is the
        // encoder's dispatch order rather than eight commits' -- and a fold that
        // lost that order would still land inside the half's 3e-3 band above
        // while moving this stage. Measured 2.3e-06 relative, so the bar is 1e-4.
        let mixtureRows = try XCTUnwrap(
            oracleStages["mixtureOut"], "the host captured no mixture"
        )
        let mixtureScale = mixtureRows.reduce(Float(0)) { max($0, abs($1)) }
        let mixtureDelta = zip(metal.readBack(workspace.residualAccumulator, count: hiddenWidth), mixtureRows)
            .reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        XCTAssertLessThanOrEqual(
            mixtureDelta / mixtureScale, 1e-4,
            "the folded mixture accumulator against the host graph"
        )
        withExtendedLifetime(engine) {}
    }

    /// The folded MLP front (slice 46) against the host rules it replaces, on
    /// the checkpoint's own weights -- and what the chain costs as device work.
    ///
    /// `encodeMLPFront` is the one place the residual add, the block read, the
    /// controller gate and the router are encoded together, so a wrong offset
    /// there is a wrong number with no error: the visit's parity case could
    /// still pass if two mistakes shifted together. This case checks each
    /// output against the rule it came from, at the published widths:
    ///
    /// - the residual against BOTH of its forms (a boundary visit is the
    ///   post-attention vector alone, not that plus the seed);
    /// - the read against `Inkling2Math.blockResidualReadVectorized`, the graph's
    ///   own rule, with the boundary append in the stack;
    /// - the gate against `Inkling2CPUForward.messageGate`, and that it CHANGED
    ///   the row (a gate skipped is invisible to every tolerance);
    /// - the selection against `Inkling2Math.route` over the host's own scores,
    ///   indices exactly.
    ///
    /// The price is the chain's own GPU window beside the host rule's time: the
    /// fold's saving is a commit (slice 45 priced one at 0.18-0.24 ms a visit),
    /// so this is the arithmetic the saving has to be worth more than.
    func testTheFoldedMLPFrontIsTheHostRule() throws {
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let summary = try inkling2MetalReadySummary(try engine.getSummary())
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let host = try Inkling2CPUForward(config: config, weights: source)
        let deviceWeights = try Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let metal = try Inkling2MetalForward(
            device: device, library: library, queue: queue, weights: deviceWeights, host: host
        )
        let workspace = try Inkling2DeviceWorkspace(device: device, config: config, stagedPositions: 8)

        let hidden = config.hiddenSize
        let topK = config.numExpertsPerToken
        // The tail's convolution output, which is the only device value the
        // front reads; the seed is the visit's input, the stack is the caller's
        // residual stack and the message the controller's vector.
        let postAttention = values(hidden, seed: 81)
        let seed = values(hidden, seed: 82)
        let stack = [values(hidden, seed: 83), values(hidden, seed: 84), values(hidden, seed: 85)]
        let message = values(hidden, seed: 86)

        func relative(_ mine: [Float], _ reference: [Float]) -> Float {
            guard !reference.isEmpty, mine.count == reference.count else { return .infinity }
            let scale = reference.reduce(Float(0)) { max($0, abs($1)) }
            return zip(mine, reference).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
                / max(scale, 1e-9)
        }

        struct Run {
            let residual: [Float]
            let input: [Float]
            let indices: [Int]
            let weights: [Float]
            /// The chain's own GPU window, in milliseconds.
            let deviceMilliseconds: Double
            /// Commit to completion on the host, in milliseconds.
            let wallMilliseconds: Double
        }

        func runFront(layer: Int, appendsSeed: Bool, message: [Float]?) throws -> Run {
            // The buffer the tail's post-attention convolution would have
            // written, staged by hand because no attention half runs here.
            _ = try metal.staging(workspace.hidden, postAttention)
            let stackForRead = appendsSeed ? stack + [seed] : stack
            let inputs = Inkling2MetalForward.Inkling2MLPFrontInputs(
                seed: seed, stack: stackForRead, message: message, appendsSeed: appendsSeed
            )
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            let arena = Inkling2ScalarArena(device: device)
            defer { arena.clear() }
            try metal.encodeMLPFront(
                encoder: encoder, layer: layer, inputs: inputs, workspace: workspace, arena: arena
            )
            encoder.endEncoding()
            let began = DispatchTime.now().uptimeNanoseconds
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            let wall = Double(DispatchTime.now().uptimeNanoseconds - began) / 1_000_000
            if let error = commandBuffer.error { throw error }
            let window = (commandBuffer.gpuEndTime - commandBuffer.gpuStartTime) * 1_000
            return Run(
                residual: metal.readBack(workspace.mlpResidual, count: hidden),
                input: metal.readBack(workspace.mlpInput, count: hidden),
                indices: metal.readBackIndices(workspace.routeIndices, count: topK),
                weights: metal.readBack(workspace.routeWeights, count: topK),
                deviceMilliseconds: window > 0 ? window : wall,
                wallMilliseconds: wall
            )
        }

        /// The host's own front, rule for rule: the residual, the read, the
        /// gate, the norm, the sigmoid router and `Inkling2Math.route`.
        func hostFront(
            layer: Int, appendsSeed: Bool, message: [Float]?
        ) throws -> (residual: [Float], input: [Float], indices: [Int], weights: [Float]) {
            let residual = appendsSeed ? postAttention : zip(seed, postAttention).map(+)
            var input = Inkling2Math.blockResidualReadVectorized(
                blockStates: appendsSeed ? stack + [seed] : stack,
                partial: residual,
                queries: [try source.matrix(.attnResMlpQuery, layer: layer)]
            )[0]
            if let message {
                input = try host.messageGate(
                    role: .controllerMlpDown, layer: layer, current: input, message: message
                )
            }
            let normed = Inkling2Math.rmsNorm(
                input, gain: try source.matrix(.mlpNorm, layer: layer), eps: config.rmsNormEps
            )
            var scores = Inkling2Math.linear(
                try source.matrix(.routerWeight, layer: layer), normed,
                rows: config.numRoutedExperts
            )
            for index in scores.indices { scores[index] = Inkling2Math.sigmoid(scores[index]) }
            let route = Inkling2Math.route(
                scores: scores, bias: try source.matrix(.routerBias, layer: layer),
                topK: topK, routeScale: config.routeScale
            )
            return (residual, input, route.indices, route.weights)
        }

        // (layer, appendsSeed, message): layer 0 has no controller weights, so
        // it is the CORE loop's layers that take the gate; the boundary form is
        // exercised twice so the two layers do not share one residual rule.
        let cases: [(layer: Int, appendsSeed: Bool, message: [Float]?)] = [
            (6, false, message),
            (6, true, message),
            (0, false, nil),
            (0, true, nil)
        ]
        var hostMilliseconds = Double.greatestFiniteMagnitude
        for (index, one) in cases.enumerated() {
            let actual = try runFront(
                layer: one.layer, appendsSeed: one.appendsSeed, message: one.message
            )
            let expected = try hostFront(
                layer: one.layer, appendsSeed: one.appendsSeed, message: one.message
            )
            let label = "layer \(one.layer)\(one.appendsSeed ? ", boundary" : "")"
                + (one.message == nil ? "" : ", gate")
            // The residual is an add or a copy, so it is exact rather than
            // approximate: a boundary visit that added the seed would differ by
            // the seed's whole magnitude.
            XCTAssertEqual(
                relative(actual.residual, expected.residual), 0, accuracy: 1e-7,
                "\(label): the residual against the host's"
            )
            XCTAssertLessThanOrEqual(
                relative(actual.input, expected.input), 1e-4,
                "\(label): the block read and gate against the host's"
            )
            XCTAssertEqual(
                actual.indices, expected.indices,
                "\(label): the selection's indices against the host's"
            )
            XCTAssertLessThanOrEqual(
                relative(actual.weights, expected.weights), 1e-5,
                "\(label): the selection's weights against the host's"
            )
            if index == 0 {
                // The gate must have moved the row: skipping it leaves every
                // tolerance above intact and the front one gate short.
                XCTAssertGreaterThan(
                    relative(actual.input, try runFront(layer: 6, appendsSeed: false, message: nil).input),
                    1e-3,
                    "the controller gate changed nothing"
                )
            }
            // The host rule's own time, best of five, for the price.
            for _ in 0..<5 {
                let began = DispatchTime.now().uptimeNanoseconds
                _ = try hostFront(layer: one.layer, appendsSeed: one.appendsSeed, message: one.message)
                hostMilliseconds = min(
                    hostMilliseconds,
                    Double(DispatchTime.now().uptimeNanoseconds - began) / 1_000_000
                )
            }
        }
        // The PRICE, warm: a chain's first commit in a young process pays
        // pipeline creation and the weights' page faults (this case's first run
        // wall was 106 ms for 0.26 ms of window), so the arm that is quoted is
        // the best of five after a discarded warm-up -- the same rule the
        // decode-position probes record ("DSV4.1 #53").
        _ = try runFront(layer: 6, appendsSeed: false, message: message)
        var deviceMilliseconds = Double.greatestFiniteMagnitude
        var wallMilliseconds = Double.greatestFiniteMagnitude
        for _ in 0..<5 {
            let one = try runFront(layer: 6, appendsSeed: false, message: message)
            deviceMilliseconds = min(deviceMilliseconds, one.deviceMilliseconds)
            wallMilliseconds = min(wallMilliseconds, one.wallMilliseconds)
        }
        print(
            String(
                format: "\u{1F50E} [inkling2 device] MLP front (warm): %.3f ms on the device (window), "
                    + "%.3f ms commit-to-done; the host rules take %.3f ms",
                deviceMilliseconds, wallMilliseconds, hostMilliseconds
            )
        )
        withExtendedLifetime(engine) {}
    }

    /// The attention half's input rule on the device, against the host's own
    /// composition, on the checkpoint's weights (slice 47).
    ///
    /// `encodeAttentionGates` is the one place the three controller gates and
    /// the three input norms are encoded together, so a wrong role (an `attn`
    /// set where the `k` one belongs), a swapped message, a gain chosen by the
    /// wrong `isFull` branch or an offset one row off is a plausible number with
    /// no error path. The case pins the three buffers the projections read
    /// against `host.messageGate` + `Inkling2Math.rmsNorm`, at a FULL core
    /// layer's gains and a sliding one's shared gain, on three DIFFERENT reads
    /// so a gate that ran on the wrong row cannot cancel.
    func testTheFoldedAttentionGatesAreTheHostRule() throws {
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let summary = try inkling2MetalReadySummary(try engine.getSummary())
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let host = try Inkling2CPUForward(config: config, weights: source)
        let deviceWeights = try Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let metal = try Inkling2MetalForward(
            device: device, library: library, queue: queue, weights: deviceWeights, host: host
        )
        let workspace = try Inkling2DeviceWorkspace(device: device, config: config, stagedPositions: 8)
        let hidden = config.hiddenSize

        func relative(_ mine: [Float], _ reference: [Float]) -> Float {
            guard !reference.isEmpty, mine.count == reference.count else { return .infinity }
            let scale = reference.reduce(Float(0)) { max($0, abs($1)) }
            return zip(mine, reference).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
                / max(scale, 1e-9)
        }

        // Both branches, at a layer that HAS what each needs: `isFull` chooses
        // the three per-projection gains or the one shared `attnNorm` -- and
        // this checkpoint's core layers are 6-10 sliding and 11, 17 full, so a
        // full core layer is the ONLY place both the gate's controllers and
        // `q/k/v_input_norm` exist together. A first cut asked for the full
        // branch at layer 6 and was refused by the catalog, which is the
        // missing-weight path doing its job.
        let slidingCore = config.loopCoreStart
        let fullCore = (config.loopCoreStart..<config.loopCoreEnd).first {
            !config.isLocalLayer($0)
        }
        guard let fullCore else {
            throw XCTSkip("this config has no full-attention layer inside the loop core")
        }
        for (layer, isFull) in [(fullCore, true), (slidingCore, false)] {
            // Three DISTINCT reads: a local layer reads its one query three
            // times in production, so a case that fed one row would let a
            // swapped row pass.
            let reads = [values(hidden, seed: 91), values(hidden, seed: 92), values(hidden, seed: 93)]
            let messages = [values(hidden, seed: 94), values(hidden, seed: 95), values(hidden, seed: 96)]
            _ = try metal.stagingRows(workspace.attnReads, reads, width: hidden)
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            // A throw below must still close the encoder: Metal asserts on
            // release, and that assertion is a process abort rather than the
            // error the case is trying to read.
            var ended = false
            defer { if !ended { encoder.endEncoding() } }
            let arena = Inkling2ScalarArena(device: device)
            defer { arena.clear() }
            try metal.encodeAttentionGates(
                encoder: encoder, layer: layer, isFull: isFull,
                messages: messages, workspace: workspace, arena: arena
            )
            encoder.endEncoding()
            ended = true
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            let actual = [
                metal.readBack(workspace.queryInput, count: hidden),
                metal.readBack(workspace.keyInput, count: hidden),
                metal.readBack(workspace.valueInput, count: hidden),
            ]
            let roles: [(Inkling2TensorRole, Inkling2TensorRole)] = [
                (.controllerAttnDown, isFull ? .qInputNorm : .attnNorm),
                (.controllerKDown, isFull ? .kInputNorm : .attnNorm),
                (.controllerVDown, isFull ? .vInputNorm : .attnNorm),
            ]
            for index in 0..<3 {
                let gated = try host.messageGate(
                    role: roles[index].0, layer: layer,
                    current: reads[index], message: messages[index]
                )
                let expected = Inkling2Math.rmsNorm(
                    gated, gain: try source.matrix(roles[index].1, layer: layer),
                    eps: config.rmsNormEps
                )
                XCTAssertLessThanOrEqual(
                    relative(actual[index], expected), 1e-4,
                    "layer \(layer)\(isFull ? ", full" : ", sliding") projection \(index)"
                )
            }
            // The gate must have MOVED each row: an entry point that skipped it
            // leaves the norms' own comparison intact and the projection inputs
            // one gate short, which is exactly the defect the visit parity
            // reports as a slow drift.
            for index in 0..<3 {
                let ungated = Inkling2Math.rmsNorm(
                    reads[index],
                    gain: try source.matrix(roles[index].1, layer: layer),
                    eps: config.rmsNormEps
                )
                XCTAssertGreaterThan(
                    relative(actual[index], ungated), 1e-3,
                    "layer \(layer): the gate changed nothing on row \(index)"
                )
            }
        }
        withExtendedLifetime(engine) {}
    }

    /// The agent half on the published checkpoint: the model writes a call, the
    /// result comes back in the family's own tool message, and the continuation
    /// answers from it.
    ///
    /// The call must be the model's OWN -- a hand-written one would measure a
    /// continuation whose call half the checkpoint never produced -- and the
    /// continuation is spliced from ids (prompt + generation + result) the way
    /// the app pins it, so a re-encode that disagreed would mean the model reads
    /// a different prompt than the one measured here.
    ///
    /// Opt-in: a host turn is minutes per position.
    /// `touch /tmp/dynamoe_inkling2_agent_turn` to run it.
    func testATurnAnswersAfterAToolResultOnThePublishedCheckpoint() async throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_agent_turn"),
            "opt-in agent turn; touch /tmp/dynamoe_inkling2_agent_turn to run"
        )
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        var shardBuffers: [UInt32: MTLBuffer] = [:]
        shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(config: config, catalog: catalog, shardBuffers: shardBuffers)
        let forward = try Inkling2CPUForward(config: config, weights: source)
        let markers = Inkling2PromptMarkers.familyDefault

        // The DEVICE executor runs the visits -- it is what ships, and it is
        // ~30x the host -- while the host graph keeps the schedule and serves
        // the small host-side pieces a visit needs. The staging is sized for
        // this turn's few hundred positions, not the checkpoint's 1M ceiling.
        let (_, library, queue) = try environment()
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let executor = try Inkling2MetalForward(
            device: device, library: library, queue: queue, weights: deviceWeights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(device: device, config: config, stagedPositions: 2_048)
        // The arena the mixture reads: without it the mmap binding is refused by
        // name on a device that cannot wire two bank segments at once. This test
        // has no origins, so the arenas are refused here and the run would be a
        // host-speed one -- hence the origins are computed for it too.
        let arenaLine = try inkling2InstallExpertArenas(
            executor: executor, weights: deviceWeights, summary: summary, snapshot: snapshot,
            config: config, catalog: catalog, positions: 2_048
        )
        XCTAssertFalse(arenaLine.contains("no arena"), arenaLine)
        addTeardownBlock { executor.removeExpertArena() }
        forward.visitRunner = { layer, pass, hidden, blockStates, messages, position in
            try executor.runVisit(
                layer: layer, pass: pass, hidden: hidden, blockStates: &blockStates,
                messages: messages, position: position, workspace: workspace
            )
        }
        defer { forward.visitRunner = nil }

        // A tool catalogue and the instruction block, as the harness builds them.
        let tools = [Inkling2ToolDeclaration(
            name: "read_file",
            description: "Read a file from disk and return its contents.",
            parameters: [
                "type": .string("object"),
                "properties": .object(["path": .object(["type": .string("string")])]),
                "required": .array([.string("path")])
            ]
        )]
        // The tool declaration alone, which the template renders itself: no
        // persona and no instruction block. The checkpoint's own template is
        // what teaches the call shape, so a live call must survive a prompt
        // that has nothing else in it -- and this is the shortest prompt that
        // can produce one.
        let system = "You are a helpful assistant."
        let ask = "Call read_file now with path /tmp/notes.txt, then tell me what it says."
        let prompt = try Inkling2Prompt().render(
            turns: [.system(system), .user([.text(ask)])], effort: 0, tools: tools
        )
        let promptIds = try tokenizer.encode(text: prompt).map { Int($0) }
        print("🔎 [inkling2 agent] prompt \(promptIds.count) token(s): \(prompt.debugDescription)")
        // The reference prompt producer: `/tmp/inkling_tool_logits_ref.py` runs
        // the pinned Transformers implementation over EXACTLY this text, and
        // the per-position comparison is only meaningful while the two are the
        // same bytes. Opt-in, because it returns before the model runs.
        if FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_prompt_only") {
            try prompt.write(toFile: "/tmp/inkling2_port_prompt.txt", atomically: true, encoding: .utf8)
            try promptIds.map(String.init).joined(separator: ",")
                .write(toFile: "/tmp/inkling2_port_prompt_ids.txt", atomically: true, encoding: .utf8)
            return
        }

        // The checkpoint reasons at length before it calls anything, and the
        // reasoning is what a small budget spends: at 64 tokens the turn ended
        // still deliberating, with no call in it.
        let settings = Inkling2TurnRunner.Settings(
            temperature: 0, topP: 1, minP: 0, topK: 1, maxTokens: 384,
            eosTokenIds: [UInt32(clamping: config.eosTokenID)]
        )
        func argmax(_ logits: [Float]) -> UInt32 {
            UInt32(logits.indices.max { logits[$0] < logits[$1] } ?? 0)
        }
        func decode(_ ids: [UInt32]) -> String {
            (try? tokenizer.decode(ids: ids)) ?? ""
        }
        let call = try Inkling2TurnRunner.run(
            forward: forward, promptTokenIds: promptIds, settings: settings,
            sample: { logits, _ in argmax(logits) },
            shouldFreeze: { text in Inkling2ToolDialect.shouldFreeze(text, markers: markers) },
            decode: decode
        )
        print("🔎 [inkling2 agent] call: \(call.finishReason.rawValue) \(call.text.debugDescription)")
        // The pinned reference's first eight ids for this exact prompt (FP32,
        // greedy, `apply_chat_template` with the same tools and system block).
        // Comparing them is what separates "the graph diverges at this length"
        // from "the model deliberates longer here": the reference calls the tool
        // and these ids are its opening.
        //
        // FP32 and not BF16: the reference's own BF16 run flips at index 4
        // (`159306`) where its FP32 run keeps going (`171960`), so a bar taken
        // from BF16 would fault this graph for the reference's rounding. The
        // port matches the FP32 continuation for these eight ids and diverges
        // after them; `Tools/inkling2_compare_logits.py` is what shows the
        // per-position size of the remaining difference.
        let referenceOpening: [UInt32] = [200001, 200008, 371, 150409, 171960, 149882, 151272, 150546]
        let opening = Array(call.generatedTokenIds.prefix(referenceOpening.count))
        print("🔎 [inkling2 agent] opening: \(opening)")
        print("🔎 [inkling2 agent] reference: \(referenceOpening)")

        // The gate: a complete call on the published checkpoint, frozen at its
        // own block, whose arguments are the ones the question named, and a
        // continuation after the result that carries the result's content.
        // Both halves are asserted: the call alone proves the graph and the
        // dialect, and the answer proves the result turn and the resume.
        XCTAssertEqual(call.finishReason, .toolFreeze, "the call turn must freeze on its complete block")
        XCTAssertEqual(opening, referenceOpening, "the opening must track the reference")
        let calls = Inkling2ToolDialect.callBlocks(in: call.text, markers: markers)
        let firstCall = try XCTUnwrap(calls.first, "the frozen text carries no complete call")
        XCTAssertEqual(firstCall.name, "read_file")
        XCTAssertEqual(firstCall.arguments["path"] as? String, "/tmp/notes.txt")

        // The result the loop would hand back, rendered the way the harness does.
        let responseJSON = #"{"tool":"read_file","status":"success","result":{"path":"/tmp/notes.txt","content":"the answer is 42"}}"#
        let payload = AgentHarness.renderToolResultForModel(responseJSON)
        let resultTurn = Inkling2ToolDialect.resultTurn(name: firstCall.name, payload: payload, markers: markers)
        XCTAssertTrue(resultTurn.hasPrefix(markers.tool + firstCall.name + markers.contentText))
        XCTAssertFalse(resultTurn.contains("<|im_start|>"), "a chatml role marker reached the result")

        // The call turn's own text ends at its end-sampling marker, which the
        // template writes after every assistant turn.
        let callTurnText = call.text.contains(markers.contentModelEndSampling)
            ? call.text : call.text + markers.contentModelEndSampling
        let continuation = prompt + callTurnText + resultTurn
        let continuationIds = try tokenizer.encode(text: continuation).map { Int($0) }
        // A turn that stopped at the end-sampling marker already carries it in
        // `generatedTokenIds`; appending it again put a SECOND copy in the
        // splice, which is what made the re-encode disagree at the end tag.
        let endTagIds: [Int] = call.text.contains(markers.contentModelEndSampling)
            ? [] : try tokenizer.encode(text: markers.contentModelEndSampling).map { Int($0) }
        let resultIds = try tokenizer.encode(text: resultTurn).map { Int($0) }
        let generatedIds: [Int] = call.generatedTokenIds.map { Int($0) }
        let splicedIds: [Int] = promptIds + generatedIds + endTagIds + resultIds
        let spliceMatches = splicedIds == continuationIds
        print(
            "🔎 [inkling2 agent] continuation: \(promptIds.count) prompt + "
                + "\(call.generatedTokenIds.count) generated + \(endTagIds.count) end + "
                + "\(resultIds.count) result = \(splicedIds.count) spliced, "
                + "\(continuationIds.count) re-encoded, splice==reencode \(spliceMatches)"
        )
        if !spliceMatches {
            let divergence = zip(splicedIds, continuationIds)
                .enumerated()
                .first { $0.element.0 != $0.element.1 }?
                .offset ?? min(splicedIds.count, continuationIds.count)
            print(
                "🔎 [inkling2 agent] diverges at \(divergence): "
                    + "spliced \(splicedIds[divergence]) vs re-encoded \(continuationIds[divergence])"
            )
        }
        XCTAssertTrue(spliceMatches, "the spliced continuation is not the re-encoded one")

        // What the app proposes: every token that went through the cache. The
        // freeze token is drawn but never forwarded.
        let forwardedTokens = promptIds.count + call.generatedTokenIds.count - 1
        let prefix = forward.reusablePrefix(
            proposedPrefix: forwardedTokens, promptTokenIds: continuationIds
        )
        print("🔎 [inkling2 agent] continuation resumes \(prefix) of \(continuationIds.count)")
        XCTAssertEqual(
            prefix, forwardedTokens,
            "the continuation resumed \(prefix), not the call turn's \(forwardedTokens) forwarded tokens"
        )

        let answer = try Inkling2TurnRunner.run(
            forward: forward, promptTokenIds: continuationIds, prefixTokens: prefix,
            settings: settings,
            sample: { logits, _ in argmax(logits) },
            decode: decode
        )
        print("🔎 [inkling2 agent] answer: \(answer.finishReason.rawValue) after \(answer.tokensGenerated) token(s)")
        print("🔎 [inkling2 agent] answer text: \(answer.text.debugDescription)")
        XCTAssertGreaterThan(answer.tokensGenerated, 0, "the continuation produced no token")
        // The result turn and the resume together: the answer can only carry
        // this word if the spliced prompt resumed from the call's own cache and
        // the tool result rendered as the template expects.
        XCTAssertTrue(
            answer.text.contains("42"),
            "the answer after the tool result must carry the content it returned"
        )
        withExtendedLifetime(engine) {}
    }

    // MARK: Divergence against the reference

    /// Position by position, the host graph's top-8 ids against the pinned
    /// Transformers reference's, on the tool prompt the agent case sends.
    ///
    /// A turn's continuation agrees with the reference for a few tokens and
    /// then diverges, and a 384-token continuation says nothing about WHERE.
    /// This does: the prompt is fixed (dumped by the agent case), so the first
    /// position whose ranking disagrees is the first position whose logits
    /// disagree, and that is the length a bisect needs.
    ///
    /// Opt-in with `/tmp/dynamoe_inkling2_agent_turn` (the dump) and the
    /// reference JSON from `INKLING_REF_DTYPE=float32 /tmp/inkling_tool_logits_ref.py`.
    ///
    /// FP32 is preferred and BF16 is the fallback: the reference disagrees with
    /// itself between the two (its BF16 run flips an argmax at two positions
    /// here), so a bar taken from BF16 faults this graph for the reference's
    /// rounding. The FP32 dump is the yardstick; BF16 is only what an older
    /// machine may have.
    func testTheHostRankingMatchesTheReferencePositionByPosition() throws {
        // Opt-in: a host walk of the whole prompt is ~46 minutes, so this is a
        // measurement rather than a gate. The DEVICE graph's per-position table
        // (`testWhereTheDeviceContinuationLeavesTheReference`) is 100 seconds and
        // is the one a turn's fidelity is judged on.
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_host_ranking"),
            "opt-in host ranking; touch /tmp/dynamoe_inkling2_host_ranking to run"
        )
        if FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_prompt_only") {
            throw XCTSkip("the agent case is in prompt-only mode")
        }
        let referencePath = ["/tmp/inkling2_tool_logits_ref_fp32.json", "/tmp/inkling2_tool_logits_ref.json"]
            .first { FileManager.default.fileExists(atPath: $0) }
            ?? "/tmp/inkling2_tool_logits_ref_fp32.json"
        print("🔎 [inkling2 logits] reference: \(referencePath)")
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: referencePath)),
              let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let promptIds = root["promptIds"] as? [Int],
              let positions = root["positions"] as? [[String: Any]] else {
            throw XCTSkip("no reference logits at \(referencePath): run /tmp/inkling_tool_logits_ref.py")
        }
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let summary = try inkling2MetalReadySummary(try engine.getSummary())
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice(), "no Metal device")
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(config: config, catalog: catalog, shardBuffers: shardBuffers)
        let forward = try Inkling2CPUForward(config: config, weights: source)
        var logits: [Float] = []
        for (position, id) in promptIds.enumerated() {
            logits = try forward.forwardToken(token: UInt32(id), position: position)
            guard let entry = positions.first(where: { ($0["position"] as? Int) == position }),
                  let expectedIds = entry["ids"] as? [Int],
                  let expectedLogits = entry["logits"] as? [Double] else { break }
            let ranking = logits.indices.sorted { logits[$0] > logits[$1] }.prefix(expectedIds.count)
            let mine = Array(ranking)
            // What is asserted is what the evidence supports: the argmax, and the
            // top-FOUR set. The exact order inside the top 8 is NOT asserted
            // because the host graph's own noise reorders near-ties -- two ids
            // 0.03 apart swap -- and the plan's Phase 2 bound (2e-2 relative on
            // the final logits) is what this graph is held to, not a ranking.
            let expectedTop4 = Set(expectedIds.prefix(4))
            let mineTop4 = Set(mine.prefix(4))
            if mine != expectedIds {
                print("🔎 [inkling2 logits] position \(position) reorders: top4 \(mineTop4 == expectedTop4 ? "same" : "DIFFERENT")")
                print("🔎 [inkling2 logits]   reference \(expectedIds) \(expectedLogits.map { round($0 * 1000) / 1000 })")
                print("🔎 [inkling2 logits]   mine      \(mine) \(mine.map { round(logits[$0] * 1000) / 1000 })")
            } else {
                print("🔎 [inkling2 logits] position \(position) agrees: \(mine)")
            }
            XCTAssertEqual(mine.first, expectedIds.first, "argmax at position \(position)")
            XCTAssertEqual(mineTop4, expectedTop4, "top-4 set at position \(position)")
        }
        withExtendedLifetime(engine) {}
    }

    // MARK: The shipped path's own logits

    /// The DEVICE path's logits, position by position: the whole prompt, then
    /// the reference's own greedy continuation, with the margin at the step this
    /// port's run left it.
    ///
    /// The ranking case above measures the HOST graph, on the prompt only. A
    /// turn runs `Inkling2MetalForward` over the prompt plus every token it has
    /// generated, so "the continuation diverges at the ninth token" needs a
    /// number no host table can give: the two distributions at that step. A
    /// near tie is the model being sensitive, a clear flip is a stage bug, and
    /// only the same input tells them apart.
    ///
    /// The reference is teacher-forced over exactly these ids
    /// (`/tmp/inkling2_ref_tail.py`, which reproduces its own greedy run), so
    /// every step up to the divergence is the reference's own path and only the
    /// suffix after it is forced.
    ///
    /// Writes `/tmp/inkling2_port_device_rows.bin` (every position's full
    /// logits, little-endian Float32, the input a stage bisect needs) beside
    /// `/tmp/inkling2_port_device_rows.json`, and prints the table.
    /// Opt-in with `/tmp/dynamoe_inkling2_tail`.
    func testWhereTheDeviceContinuationLeavesTheReference() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_tail"),
            "opt-in device divergence; touch /tmp/dynamoe_inkling2_tail to run"
        )
        let tailPath = ["/tmp/inkling2_tool_logits_tail_fp32.json", "/tmp/inkling2_tool_logits_tail.json"]
            .first { FileManager.default.fileExists(atPath: $0) } ?? ""
        guard let tailData = try? Data(contentsOf: URL(fileURLWithPath: tailPath)),
              let tailRoot = try? JSONSerialization.jsonObject(with: tailData) as? [String: Any],
              let promptIds = tailRoot["promptIds"] as? [Int],
              let continuation = tailRoot["continuation"] as? [Int],
              let tailPositions = tailRoot["positions"] as? [[String: Any]] else {
            throw XCTSkip("no reference tail at \(tailPath): run /tmp/inkling2_ref_tail.py")
        }
        // The prompt's own table comes from the full-range dump when it exists:
        // the tail file only carries the positions the continuation needs.
        var reference: [Int: (ids: [Int], logits: [Double])] = [:]
        func absorb(_ entries: [[String: Any]]) {
            for entry in entries {
                guard let position = entry["position"] as? Int,
                      let ids = entry["ids"] as? [Int],
                      let logits = entry["logits"] as? [Double] else { continue }
                reference[position] = (ids, logits)
            }
        }
        absorb(tailPositions)
        if let data = try? Data(contentsOf: URL(fileURLWithPath: "/tmp/inkling2_tool_logits_ref_fp32.json")),
           let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let entries = root["positions"] as? [[String: Any]] {
            absorb(entries)
        }
        print("🔎 [inkling2 device] reference: \(tailPath), \(reference.count) position(s)")
        // The reference's full rows for the tail, so the cosine is over the whole
        // vocabulary and not only over the eight ids both sides printed.
        var fullReference: (first: Int, width: Int, rows: [Float])?
        if let indexData = try? Data(contentsOf: URL(fileURLWithPath: "/tmp/inkling2_tool_logits_tail_fp32.index.json")),
           let index = try? JSONSerialization.jsonObject(with: indexData) as? [String: Any],
           let first = index["firstPosition"] as? Int,
           let width = index["rowWidth"] as? Int,
           let count = index["rowCount"] as? Int,
           let bin = try? Data(contentsOf: URL(fileURLWithPath: "/tmp/inkling2_tool_logits_tail_fp32.bin")) {
            let floats: [Float] = bin.withUnsafeBytes { raw in
                (0..<(count * width)).map { raw.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self) }
            }
            fullReference = (first, width, floats)
        }

        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let summary = try inkling2MetalReadySummary(try engine.getSummary())
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let (device, library, queue) = try environment()
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(config: config, catalog: catalog, shardBuffers: shardBuffers)
        let forward = try Inkling2CPUForward(config: config, weights: source)
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let executor = try Inkling2MetalForward(
            device: device, library: library, queue: queue, weights: deviceWeights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(device: device, config: config, stagedPositions: 2_048)
        forward.visitRunner = { layer, pass, hidden, blockStates, messages, position in
            try executor.runVisit(
                layer: layer, pass: pass, hidden: hidden, blockStates: &blockStates,
                messages: messages, position: position, workspace: workspace
            )
        }
        defer { forward.visitRunner = nil }

        let inputIds = promptIds + continuation
        var rows: [[Float]] = []
        rows.reserveCapacity(inputIds.count)
        let started = Date()
        for (position, id) in inputIds.enumerated() {
            rows.append(try forward.forwardToken(token: UInt32(id), position: position))
        }
        let elapsed = Date().timeIntervalSince(started)
        print("🔎 [inkling2 device] walked \(inputIds.count) position(s) in \(round(elapsed * 10) / 10) s")

        func ranking(_ values: [Float], _ count: Int) -> [Int] {
            Array(values.indices.sorted { values[$0] > values[$1] }.prefix(count))
        }
        func cosine(_ a: [Float], _ b: ArraySlice<Float>) -> Double {
            var dot = 0.0, left = 0.0, right = 0.0
            for index in 0..<min(a.count, b.count) {
                let value = Double(a[index])
                let other = Double(b[b.startIndex + index])
                dot += value * other
                left += value * value
                right += other * other
            }
            return dot / (left.squareRoot() * right.squareRoot())
        }

        // The prompt half: the same comparison the ranking case makes on the
        // host, so the two paths' fidelity is one table apart.
        var promptScored = 0, promptArgmax = 0, promptTop4 = 0
        for position in 0..<min(promptIds.count, rows.count) {
            guard let expected = reference[position] else { continue }
            let mine = ranking(rows[position], 8)
            promptScored += 1
            if mine.first == expected.ids.first { promptArgmax += 1 }
            if Set(mine.prefix(4)) == Set(expected.ids.prefix(4)) { promptTop4 += 1 }
            guard mine.first != expected.ids.first || Set(mine.prefix(4)) != Set(expected.ids.prefix(4)) else {
                continue
            }
            print("🔎 [inkling2 device] prompt \(position): mine \(mine.prefix(4)) ref \(expected.ids.prefix(4))")
        }
        print("🔎 [inkling2 device] prompt: argmax \(promptArgmax)/\(promptScored), top-4 \(promptTop4)/\(promptScored) against FP32")

        // The continuation: every step's distribution, and the margin at the
        // step the two paths part. This is the table the gate has been missing.
        let promptCount = promptIds.count
        var entries: [[String: Any]] = []
        for step in 0..<continuation.count {
            let position = promptCount + step
            guard position < rows.count else { break }
            let row = rows[position]
            let mine = ranking(row, 8)
            let following = step + 1 < continuation.count ? continuation[step + 1] : -1
            var entry: [String: Any] = [
                "position": position,
                "step": step,
                "inputId": continuation[step],
                "following": following,
                "ids": mine,
                "logits": mine.map { Double(row[$0]) },
            ]
            if let expected = reference[position] {
                entry["referenceIds"] = expected.ids
                entry["referenceLogits"] = expected.logits
            }
            if let fullReference, position >= fullReference.first,
               position < fullReference.first + fullReference.rows.count / max(1, fullReference.width) {
                let offset = (position - fullReference.first) * fullReference.width
                let slice = fullReference.rows[offset..<(offset + fullReference.width)]
                entry["cosine"] = cosine(row, slice)
            }
            entries.append(entry)
            let agrees: Bool? = reference[position].map { $0.ids.first == mine.first }
            let detail: String
            if let expected = reference[position] {
                let margin = expected.logits[0] - expected.logits[1]
                let rank = expected.ids.firstIndex(of: mine[0]).map { "#\($0 + 1)" } ?? "outside top-8"
                detail = String(
                    format: "ref %@ %.3f (margin %.3f), mine %@ %.3f (%@), next %d",
                    String(describing: expected.ids[0]), expected.logits[0], margin,
                    String(describing: mine[0]), row[mine[0]], rank, following
                )
            } else {
                detail = "no reference row"
            }
            let verdict = agrees == true ? "agrees" : "DIFFERENT"
            let cosineText = entry["cosine"].map { String(format: "%.6f", $0 as? Double ?? 0) } ?? "-"
            print("🔎 [inkling2 device] step \(step) pos \(position) \(verdict): \(detail), cos \(cosineText)")
        }

        let flat = rows.flatMap { $0 }
        try flat.withUnsafeBufferPointer { buffer in
            try Data(buffer: buffer).write(to: URL(fileURLWithPath: "/tmp/inkling2_port_device_rows.bin"))
        }
        let dump: [String: Any] = [
            "promptIds": promptIds,
            "continuation": continuation,
            "positionCount": rows.count,
            "rowWidth": rows.first?.count ?? 0,
            "reference": tailPath,
            "seconds": elapsed,
            "promptArgmaxAgreement": promptArgmax,
            "promptTop4Agreement": promptTop4,
            "promptScored": promptScored,
            "positions": entries,
        ]
        try JSONSerialization.data(withJSONObject: dump, options: [.prettyPrinted])
            .write(to: URL(fileURLWithPath: "/tmp/inkling2_port_device_rows.json"))
        print("🔎 [inkling2 device] wrote \(rows.count) position(s) to /tmp/inkling2_port_device_rows.bin")
        // Structural, so a truncated walk cannot read as a result: one row per
        // input id at the checkpoint's own width, every value finite.
        XCTAssertEqual(rows.count, inputIds.count, "a row per input position")
        XCTAssertGreaterThan(rows.first?.count ?? 0, 0, "a non-empty vocabulary")
        XCTAssertTrue(rows.allSatisfy { $0.allSatisfy(\.isFinite) }, "every logit finite")
        withExtendedLifetime(engine) {}
    }

    // MARK: The whole device stack against the host

    /// Visit by visit, the device executor's output against the host graph's,
    /// on the real checkpoint at the real widths.
    ///
    /// `testTheDeviceVisitMatchesTheHostGraph` compares ONE visit, with a
    /// synthetic hidden state and a one-entry stack, at a 3e-3 bar. A position
    /// runs 48 visits over the same weights and its logits are the final read
    /// over the whole stack, so a defect that only grows with the stack, with a
    /// pass's messages, or with the visit index can stay invisible there while
    /// the logits are already far from the host's. That is exactly what
    /// happened: the dynamic K/V convolution of a FULL-attention layer read its
    /// taps as the static one's channel-major, oldest-first layout, so visits
    /// 0-4 (all local) agreed to 1e-6, the first full layer sat at 5.6e-2, and
    /// the logits at position 0 were 2.3e-1 off the host until it was fixed.
    ///
    /// Position 0 covers every one of the 48 visits and is what the default run
    /// takes; `/tmp/dynamoe_inkling2_visit_parity` adds position 1, which is the
    /// only one that attends over a row of HISTORY. The bar is 1e-3 -- three
    /// orders above the ~2e-6 this graph measures, and two below the defect it
    /// exists to catch.
    func testEveryVisitMatchesTheHostAtThePublishedWidths() throws {
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        // The agent gate's own prompt: the graph the turn runs, without the turn.
        let tools = [Inkling2ToolDeclaration(
            name: "read_file",
            description: "Read a file from disk and return its contents.",
            parameters: [
                "type": .string("object"),
                "properties": .object(["path": .object(["type": .string("string")])]),
                "required": .array([.string("path")])
            ]
        )]
        let prompt = try Inkling2Prompt().render(
            turns: [
                .system("You are a helpful assistant."),
                .user([.text("Call read_file now with path /tmp/notes.txt, then tell me what it says.")])
            ],
            effort: 0, tools: tools
        )
        let promptIds = try tokenizer.encode(text: prompt).map { Int($0) }
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let (device, library, queue) = try environment()
        var shardBuffers: [UInt32: MTLBuffer] = [:]
        shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(config: config, catalog: catalog, shardBuffers: shardBuffers)
        let host = try Inkling2CPUForward(config: config, weights: source)
        // The device runs through the forward it is walking: `runVisit` reads
        // `host.states` for the KV rows its kernels append to, so pointing it at
        // a different forward would run the graph over a cache nobody wrote.
        let deviceHost = try Inkling2CPUForward(config: config, weights: source)
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let metal = try Inkling2MetalForward(
            device: device, library: library, queue: queue, weights: deviceWeights, host: deviceHost
        )
        let workspace = try Inkling2DeviceWorkspace(device: device, config: config, stagedPositions: 2_048)
        // The arenas a turn installs. Without them the mixture's mmap binding is
        // refused by name on a device that cannot wire two bank segments at
        // once, which is this one -- so a 48-visit walk has to run the way a
        // turn runs it.
        let arenaLine = try inkling2InstallExpertArenas(
            executor: metal, weights: deviceWeights, summary: summary, snapshot: snapshot,
            config: config, catalog: catalog, positions: 2_048
        )
        XCTAssertFalse(arenaLine.contains("no arena"), arenaLine)
        print("🔎 [inkling2 parity] arenas:\(arenaLine)")
        addTeardownBlock { metal.removeExpertArena() }

        var hostVisits: [Int: [Float]] = [:]
        var hostOrder: [(index: Int, layer: Int, pass: Int)] = []
        host.onVisitComplete = { index, layer, pass, output in
            hostVisits[index] = output
            hostOrder.append((index, layer, pass))
        }
        var deviceVisits: [Int: [Float]] = [:]

        func worst(_ actual: [Float], _ expected: [Float]) -> (relative: Float, cosine: Double) {
            guard actual.count == expected.count, !actual.isEmpty else { return (.infinity, 0) }
            var scale: Float = 0, maximum: Float = 0, dot = 0.0, left = 0.0, right = 0.0
            for index in 0..<actual.count {
                scale = max(scale, abs(expected[index]))
                maximum = max(maximum, abs(actual[index] - expected[index]))
                let a = Double(actual[index]), b = Double(expected[index])
                dot += a * b
                left += a * a
                right += b * b
            }
            return (scale > 0 ? maximum / scale : 0, dot / (left.squareRoot() * right.squareRoot()))
        }

        let extended = FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_visit_parity")
        let positions = min(extended ? 2 : 1, promptIds.count)
        for position in 0..<positions {
            hostVisits.removeAll()
            hostOrder.removeAll()
            let hostLogits = try host.forwardToken(token: UInt32(promptIds[position]), position: position)

            deviceVisits.removeAll()
            deviceHost.visitRunner = { layer, pass, hidden, blockStates, messages, visitPosition in
                let (output, queries) = try metal.runVisit(
                    layer: layer, pass: pass, hidden: hidden, blockStates: &blockStates,
                    messages: messages, position: visitPosition, workspace: workspace
                )
                if let index = try? deviceHost.visitIndex(layer: layer, pass: pass) {
                    deviceVisits[index] = output
                }
                return (output, queries)
            }
            let deviceLogits = try deviceHost.forwardToken(token: UInt32(promptIds[position]), position: position)
            deviceHost.visitRunner = nil

            let logits = worst(deviceLogits, hostLogits)
            print(String(
                format: "🔎 [inkling2 parity] position %d logits: rel %.3e cos %.6f",
                position, logits.relative, logits.cosine
            ))
            var firstBad: Int?
            var worstVisit: (index: Int, relative: Float) = (-1, 0)
            for entry in hostOrder {
                guard let expected = hostVisits[entry.index], let actual = deviceVisits[entry.index] else {
                    print("🔎 [inkling2 parity] visit \(entry.index) missing on one side")
                    continue
                }
                let error = worst(actual, expected)
                if error.relative > worstVisit.relative {
                    worstVisit = (entry.index, error.relative)
                }
                if firstBad == nil && error.relative > 1e-2 {
                    firstBad = entry.index
                }
                print(String(
                    format: "🔎 [inkling2 parity] visit %2d layer %2d pass %d: rel %.3e cos %.6f",
                    entry.index, entry.layer, entry.pass, error.relative, error.cosine
                ))
            }
            print("🔎 [inkling2 parity] position \(position): first visit over 1e-2 = \(firstBad.map(String.init) ?? "none"), worst \(worstVisit.index) at \(worstVisit.relative)")
            // Structural: every visit ran on both sides and the loop's own
            // schedule is the same one -- a missing visit would otherwise read
            // as "no visit over the bar".
            XCTAssertEqual(deviceVisits.count, hostVisits.count, "every visit on both sides")
            XCTAssertLessThanOrEqual(
                logits.relative, 1e-3, "position \(position)'s logits against the host"
            )
            XCTAssertLessThanOrEqual(
                worstVisit.relative, 1e-3, "visit \(worstVisit.index) at position \(position)"
            )
        }
        withExtendedLifetime(engine) {}
    }

    // MARK: One position on one commit (slice 49)

    /// The convolution-history mirror is the host's `pushConvolution`, written
    /// as a rotation instead of a shift.
    ///
    /// The host drops the oldest row with `removeFirst`; the mirror overwrites
    /// it in place at `next % depth` and reads its oldest at `next - count`. A
    /// mirror that only ever wrote row 0 would agree for the first `depth`
    /// pushes and diverge silently afterwards, so this fixture pushes FIVE at a
    /// depth of three -- two wraps -- and reads every row back both the way the
    /// kernel binds it (base + row) and the way a host turn needs it
    /// (`syncHistoryToHost`).
    func testTheDeviceHistoryMirrorRotatesLikeTheHostPush() throws {
        let (device, _, queue) = try environment()
        let config = try Inkling2Config.decode(jsonData: Data(Inkling2ConfigTests.smallJSON.utf8))
        let depth = max(1, config.convKernelSize - 1)
        XCTAssertEqual(depth, 3, "the fixture's history depth")
        let widths = [
            config.numKeyValueHeads * config.headDim,
            config.numKeyValueHeads * config.headDim,
            config.hiddenSize,
            config.hiddenSize,
        ]
        let mirror = try Inkling2DevicePositionState(device: device, config: config, visitCount: 1)
        let pushed = Inkling2VisitState(
            isFullAttention: true, window: 8, stateWidths: widths, historyDepth: depth
        )
        let writtenBack = Inkling2VisitState(
            isFullAttention: true, window: 8, stateWidths: widths, historyDepth: depth
        )
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
        let blit = try XCTUnwrap(commandBuffer.makeBlitCommandEncoder())
        for round in 0..<5 {
            for index in widths.indices {
                let row = values(widths[index], seed: round &* 7 &+ index &* 3 &+ 1)
                pushed.pushConvolution(index, value: row)
                writtenBack.pushConvolution(index, value: row)
                let source = try buffer(device, row)
                let write = mirror.historyWriteRow(visit: 0, index: index)
                blit.copy(
                    from: source, sourceOffset: 0,
                    to: mirror.historyMirrors[0][index],
                    destinationOffset: write * widths[index] * MemoryLayout<Float>.stride,
                    size: widths[index] * MemoryLayout<Float>.stride
                )
                mirror.noteDevicePush(visit: 0, index: index)
            }
        }
        blit.endEncoding()
        commandBuffer.commit()
        commandBuffer.waitUntilCompleted()
        if let error = commandBuffer.error { throw error }

        for index in widths.indices {
            let rows = mirror.historyRows(visit: 0, index: index)
            let base = mirror.historyBase(visit: 0, index: index)
            XCTAssertEqual(rows, pushed.history(index).count, "history \(index)'s row count")
            XCTAssertEqual(rows, depth, "history \(index) is at its depth after five pushes")
            let pointer = mirror.historyMirrors[0][index].contents()
                .bindMemory(to: Float.self, capacity: depth * widths[index])
            for row in 0..<rows {
                let slot = (base + row) % depth
                let actual = Array(UnsafeBufferPointer(
                    start: pointer + slot * widths[index], count: widths[index]
                ))
                XCTAssertEqual(
                    actual, pushed.history(index)[row],
                    "history \(index) row \(row) at slot \(slot)"
                )
            }
        }
        mirror.syncHistoryToHost(visit: 0, state: writtenBack)
        for index in widths.indices {
            XCTAssertEqual(
                writtenBack.history(index), pushed.history(index),
                "history \(index) after the write-back"
            )
        }
    }

    /// The position loop's stack, as the schedule moves it: the boundary
    /// append, the snapshot, and the restore every pass restarts from.
    ///
    /// The counts are host integers and the rows are device buffers, so a
    /// restore that blitted the wrong row count would leave the NEXT read
    /// attending over the previous pass's stack.
    func testThePositionStackSnapshotRestoresItsRows() throws {
        let (device, _, queue) = try environment()
        let config = try Inkling2Config.decode(jsonData: Data(Inkling2ConfigTests.smallJSON.utf8))
        let state = try Inkling2DevicePositionState(device: device, config: config, visitCount: 1)
        let width = config.hiddenSize
        let rowBytes = width * MemoryLayout<Float>.stride
        var host: [[Float]] = []
        var snapshot: [[Float]] = []
        let rows = (0..<6).map { values(width, seed: $0 &* 11 &+ 1) }

        func append(_ row: [Float]) throws {
            let source = try buffer(device, row)
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let blit = try XCTUnwrap(commandBuffer.makeBlitCommandEncoder())
            blit.copy(
                from: source, sourceOffset: 0, to: state.blocks,
                destinationOffset: state.blocksCount * rowBytes, size: rowBytes
            )
            blit.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            host.append(row)
            state.noteAppend()
        }

        func takeSnapshot() throws {
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let blit = try XCTUnwrap(commandBuffer.makeBlitCommandEncoder())
            let count = state.blocksCount
            blit.copy(
                from: state.blocks, sourceOffset: 0, to: state.snapshotBlocks,
                destinationOffset: 0, size: count * rowBytes
            )
            blit.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            snapshot = host
            state.noteSnapshot()
        }

        func restart() throws {
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let blit = try XCTUnwrap(commandBuffer.makeBlitCommandEncoder())
            let count = state.snapshotCount
            blit.copy(
                from: state.snapshotBlocks, sourceOffset: 0, to: state.blocks,
                destinationOffset: 0, size: count * rowBytes
            )
            blit.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            host = snapshot
            state.restoreSnapshot()
        }

        state.beginPosition()
        try append(rows[0])
        try takeSnapshot()
        try append(rows[1])
        try restart()
        XCTAssertEqual(state.blocksCount, snapshot.count)
        try append(rows[2])
        try append(rows[3])
        try restart()
        try append(rows[4])

        XCTAssertEqual(state.blocksCount, host.count, "the count")
        let pointer = state.blocks.contents().bindMemory(to: Float.self, capacity: host.count * width)
        for row in host.indices {
            let actual = Array(UnsafeBufferPointer(start: pointer + row * width, count: width))
            XCTAssertEqual(actual, host[row], "row \(row)")
        }
        XCTAssertEqual(host, [rows[0], rows[4]], "the restores kept the pre-loop row only")
    }

    /// What a visit's blit step costs on the device.
    ///
    /// A position loop has to move five small regions between two visits'
    /// dispatches -- four convolution-history pushes and the mixture
    /// accumulator's clear -- and none of them is a copy the host could make
    /// instead (the values are the previous visit's GPU output). This prices
    /// them the way the port prices every seam: the same 48 visits of the same
    /// trivial dispatch, with and without the blit encoder in front of each, in
    /// one process and one build.
    func testWhatAVisitsBlitStepCostsOnTheDevice() throws {
        let (device, library, queue) = try environment()
        let pipeline = try XCTUnwrap(
            try device.makeComputePipelineState(
                function: XCTUnwrap(library.makeFunction(name: "vector_add_f32"))
            )
        )
        let width = 1_024
        let bytes = width * MemoryLayout<Float>.stride
        let a = try buffer(device, values(width, seed: 1))
        let b = try buffer(device, values(width, seed: 2))
        let out = try buffer(device, [Float](repeating: 0, count: width))
        let source = try buffer(device, values(width, seed: 3))
        let mirrors = try (0..<5).map { _ in
            try XCTUnwrap(device.makeBuffer(length: 4 * bytes, options: .storageModeShared))
        }
        let visits = 48

        func encode(withBlits: Bool) throws -> (cpu: Double, gpu: Double) {
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            for visit in 0..<visits {
                if withBlits {
                    let blit = try XCTUnwrap(commandBuffer.makeBlitCommandEncoder())
                    for (index, mirror) in mirrors.enumerated() {
                        blit.copy(
                            from: source, sourceOffset: 0, to: mirror,
                            destinationOffset: ((visit + index) % 4) * bytes, size: bytes
                        )
                    }
                    blit.endEncoding()
                }
                let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                encoder.setComputePipelineState(pipeline)
                encoder.setBuffer(a, offset: 0, index: 0)
                encoder.setBuffer(b, offset: 0, index: 1)
                encoder.setBuffer(out, offset: 0, index: 2)
                var count = UInt32(width)
                encoder.setBytes(&count, length: MemoryLayout<UInt32>.stride, index: 3)
                encoder.dispatchThreads(
                    MTLSize(width: width, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                )
                encoder.endEncoding()
            }
            let began = DispatchTime.now().uptimeNanoseconds
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            let drained = DispatchTime.now().uptimeNanoseconds
            return (
                Double(drained - began) / 1e6,
                (commandBuffer.gpuEndTime - commandBuffer.gpuStartTime) * 1_000
            )
        }

        var plain: [(cpu: Double, gpu: Double)] = []
        var blitted: [(cpu: Double, gpu: Double)] = []
        for round in 0..<6 {
            if round % 2 == 0 {
                plain.append(try encode(withBlits: false))
                blitted.append(try encode(withBlits: true))
            } else {
                blitted.append(try encode(withBlits: true))
                plain.append(try encode(withBlits: false))
            }
        }
        func mean(
            _ samples: [(cpu: Double, gpu: Double)],
            _ key: ((cpu: Double, gpu: Double)) -> Double
        ) -> Double {
            let measured = Array(samples.dropFirst())
            return measured.map(key).reduce(0, +) / Double(measured.count)
        }
        let plainGpu = mean(plain, \.gpu)
        let blittedGpu = mean(blitted, \.gpu)
        let plainCpu = mean(plain, \.cpu)
        let blittedCpu = mean(blitted, \.cpu)
        print(String(
            format: "\u{1F50E} [inkling2 blit] %d visits of one dispatch: gpu %.3f -> %.3f ms "
                + "(%.3f us a visit, %.1f us a blit), wall %.3f -> %.3f (%.3f us a visit)",
            visits, plainGpu, blittedGpu,
            (blittedGpu - plainGpu) * 1_000 / Double(visits),
            (blittedGpu - plainGpu) * 1_000 / Double(visits) / Double(mirrors.count),
            plainCpu, blittedCpu, (blittedCpu - plainCpu) * 1_000 / Double(visits)
        ))
        // The direction is the assertion: a blit step that cost nothing would
        // mean the loop's five copies are free, and the slice's accounting says
        // they are not.
        XCTAssertGreaterThan(
            blittedGpu, plainGpu,
            "the blit step must cost device time, or it is not what the loop pays"
        )
    }

    /// One position on ONE commit is the per-visit walk, visit by visit.
    ///
    /// Three arms, each its own forward and executor over the same shards: the
    /// per-visit walk (what ships before this slice, and what the parity case
    /// has always compared), the position loop committing per visit (so every
    /// visit's output is read back and the state plumbing is checked on its
    /// own), and the shipping loop (one commit, nothing read back per visit).
    ///
    /// The last two must agree BIT for bit, because a commit boundary is not
    /// arithmetic; the loop against the walk is held to the parity case's own
    /// 1e-3 bar. Opt-in for a second position:
    /// `touch /tmp/dynamoe_inkling2_position_parity`. One position is not
    /// enough for every state this checks (`sconv_kernel_size` is 4, so the
    /// convolution mirror's ring only wraps at position 4), which is why
    /// `testWhatAPrefillChunkPaysForItsLogits` compares EVERY position of the
    /// first chunk and is not opt-in for that comparison: this case installs
    /// three arenas a position, and eight of those is more memory than the run
    /// needs to answer the question.
    func testAPositionOnOneCommitMatchesTheVisitsWalk() throws {
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let prompt = try Inkling2Prompt().render(
            turns: [
                .system("You are a helpful assistant."),
                .user([.text("Name the capital of France, then the capital of Japan.")])
            ],
            effort: 0, tools: []
        )
        let promptIds = try tokenizer.encode(text: prompt).map { Int($0) }
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let (device, library, queue) = try environment()
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )

        func makeArm() throws -> (
            forward: Inkling2CPUForward, metal: Inkling2MetalForward,
            workspace: Inkling2DeviceWorkspace
        ) {
            let forward = try Inkling2CPUForward(config: config, weights: source)
            let weights = Inkling2DeviceWeights(
                config: config, catalog: catalog, shardBuffers: shardBuffers,
                fileOrigins: InferenceEngine.shardFileOrigins(
                    original: rawSummary, segmented: summary
                )
            )
            let metal = try Inkling2MetalForward(
                device: device, library: library, queue: queue,
                weights: weights, host: forward
            )
            let workspace = try Inkling2DeviceWorkspace(
                device: device, config: config, stagedPositions: 2_048
            )
            let line = try inkling2InstallExpertArenas(
                executor: metal, weights: weights, summary: summary, snapshot: snapshot,
                config: config, catalog: catalog, positions: 2_048
            )
            XCTAssertFalse(line.contains("no arena"), line)
            return (forward, metal, workspace)
        }

        func worst(_ actual: [Float], _ expected: [Float]) -> Float {
            guard actual.count == expected.count, !actual.isEmpty else { return .infinity }
            var scale: Float = 0
            var maximum: Float = 0
            for index in 0..<actual.count {
                scale = max(scale, abs(expected[index]))
                maximum = max(maximum, abs(actual[index] - expected[index]))
            }
            return scale > 0 ? maximum / scale : maximum
        }

        let extended = FileManager.default.fileExists(
            atPath: "/tmp/dynamoe_inkling2_position_parity"
        )
        let positions = min(extended ? 2 : 1, promptIds.count)
        for position in 0..<positions {
            // A: the per-visit walk.
            var walkLogits: [Float] = []
            var walkVisits: [Int: [Float]] = [:]
            do {
                let arm = try makeArm()
                defer { arm.metal.removeExpertArena() }
                arm.forward.visitRunner = { layer, pass, hidden, blockStates, messages, visitPosition in
                    let (output, queries) = try arm.metal.runVisit(
                        layer: layer, pass: pass, hidden: hidden, blockStates: &blockStates,
                        messages: messages, position: visitPosition, workspace: arm.workspace
                    )
                    if let index = try? arm.forward.visitIndex(layer: layer, pass: pass) {
                        walkVisits[index] = output
                    }
                    return (output, queries)
                }
                arm.forward.headRunner = {
                    try arm.metal.headLogits(hidden: $0, workspace: arm.workspace)
                }
                walkLogits = try arm.forward.forwardToken(
                    token: UInt32(promptIds[position]), position: position
                )
            }

            // B: the loop, committing per visit so each output is readable.
            var loopLogitsPerVisit: [Float] = []
            var loopVisits: [Int: [Float]] = [:]
            do {
                let arm = try makeArm()
                defer { arm.metal.removeExpertArena() }
                arm.metal.positionCommitEveryVisit = true
                arm.forward.positionRunner = { visitPosition, embedding in
                    try arm.metal.runPosition(
                        embedding, position: visitPosition, workspace: arm.workspace
                    )
                }
                arm.forward.headRunner = {
                    try arm.metal.headLogits(hidden: $0, workspace: arm.workspace)
                }
                loopLogitsPerVisit = try arm.forward.forwardToken(
                    token: UInt32(promptIds[position]), position: position
                )
                loopVisits = arm.metal.positionVisitOutputs
            }

            // C: the shipping loop, one commit and nothing read back per visit.
            var loopLogits: [Float] = []
            do {
                let arm = try makeArm()
                defer { arm.metal.removeExpertArena() }
                arm.forward.positionRunner = { visitPosition, embedding in
                    try arm.metal.runPosition(
                        embedding, position: visitPosition, workspace: arm.workspace
                    )
                }
                arm.forward.headRunner = {
                    try arm.metal.headLogits(hidden: $0, workspace: arm.workspace)
                }
                loopLogits = try arm.forward.forwardToken(
                    token: UInt32(promptIds[position]), position: position
                )
                XCTAssertEqual(
                    arm.metal.positionVisitOutputs.count, 0,
                    "the shipping loop reads nothing back per visit"
                )
            }

            XCTAssertEqual(loopLogits, loopLogitsPerVisit, "a commit boundary is not arithmetic")
            var worstVisit: (index: Int, relative: Float) = (-1, 0)
            for (index, expected) in walkVisits {
                guard let actual = loopVisits[index] else {
                    XCTFail("visit \(index) missing from the position loop")
                    continue
                }
                let error = worst(actual, expected)
                if error > worstVisit.relative { worstVisit = (index, error) }
                print(String(
                    format: "\u{1F50E} [inkling2 position] visit %2d: rel %.3e", index, error
                ))
            }
            XCTAssertEqual(loopVisits.count, walkVisits.count, "every visit on both sides")
            print(String(
                format: "\u{1F50E} [inkling2 position] %d: logits rel %.3e (per-visit commits %.3e), "
                    + "worst visit %d at %.3e",
                position, worst(loopLogits, walkLogits), worst(loopLogitsPerVisit, walkLogits),
                worstVisit.index, worstVisit.relative
            ))
            XCTAssertLessThanOrEqual(
                worst(loopLogits, walkLogits), 1e-3,
                "position \(position)'s logits against the per-visit walk"
            )
            XCTAssertLessThanOrEqual(
                worstVisit.relative, 1e-3,
                "visit \(worstVisit.index) at position \(position)"
            )
        }
        withExtendedLifetime(engine) {}
    }

    /// A chunk of positions is the per-position walk.
    ///
    /// The slot kernels compute the same dot product as their per-position
    /// siblings, so the two forms differ only in reduction order -- which is
    /// exactly the difference that can flip a top-8 of 128 experts. The gate is
    /// therefore threefold: a chunk of ONE against the walk (bit-identical, and
    /// the case that isolates a visit's own encoding), every position of the
    /// whole prompt against the walk, and the GREEDY token at every position,
    /// because a routing flip moves the answer and a tolerance alone would not
    /// notice.
    ///
    /// Both arms run the app's own entry (`forwardBlock`, which asks every
    /// position for logits) so the seam under test is the one production uses.
    func testAChunkOfEightIsThePerPositionWalk() throws {
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let prompt = try Inkling2Prompt().render(
            turns: [
                .system("You are a helpful assistant."),
                .user([.text("Name the capital of France, then the capital of Japan.")])
            ],
            effort: 0, tools: []
        )
        let promptIds = try tokenizer.encode(text: prompt).map { Int($0) }
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let (device, library, queue) = try environment()
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )

        func worst(_ actual: [Float], _ expected: [Float]) -> Float {
            guard actual.count == expected.count, !actual.isEmpty else { return .infinity }
            var scale: Float = 0
            var maximum: Float = 0
            for index in 0..<actual.count {
                scale = max(scale, abs(expected[index]))
                maximum = max(maximum, abs(actual[index] - expected[index]))
            }
            return scale > 0 ? maximum / scale : maximum
        }

        /// One arm: a fresh executor, a fresh sequence, a fresh arena.
        func run(
            chunked: Bool, count: Int,
            onVisit: ((Int, [Float]) -> Void)? = nil
        ) throws -> [[Float]] {
            let forward = try Inkling2CPUForward(config: config, weights: source)
            let weights = try Inkling2DeviceWeights(
                config: config, catalog: catalog, shardBuffers: shardBuffers,
                fileOrigins: InferenceEngine.shardFileOrigins(
                    original: rawSummary, segmented: summary
                )
            )
            let metal = try Inkling2MetalForward(
                device: device, library: library, queue: queue,
                weights: weights, host: forward
            )
            let workspace = try Inkling2DeviceWorkspace(
                device: device, config: config, stagedPositions: 2_048
            )
            let line = try inkling2InstallExpertArenas(
                executor: metal, weights: weights, summary: summary, snapshot: snapshot,
                config: config, catalog: catalog, positions: 2_048
            )
            XCTAssertFalse(line.contains("no arena"), line)
            defer { metal.removeExpertArena() }
            forward.positionsRunner = { embeddings, blockPositions, wants in
                try metal.runPositions(
                    embeddings: embeddings, positions: blockPositions,
                    workspace: workspace, storage: .float32, wantsOutput: wants
                )
            }
            forward.headRunner = {
                try metal.headLogits(hidden: $0, workspace: workspace)
            }
            let previous = Inkling2MetalForward.batchesPrefillProjections
            Inkling2MetalForward.batchesPrefillProjections = chunked
            defer { Inkling2MetalForward.batchesPrefillProjections = previous }
            // Each arm's own per-visit read-back: the per-position loop's
            // `positionCommitEveryVisit` and the chunk driver's equivalent. The
            // `defer` is at FUNCTION scope on purpose -- inside the `if` below it
            // would fire when that block exits, i.e. before the run.
            if onVisit != nil {
                if chunked {
                    metal.recordsChunkVisitOutputs = true
                } else {
                    metal.positionCommitEveryVisit = true
                }
            }
            defer {
                let source = chunked ? metal.chunkVisitOutputs : metal.positionVisitOutputs
                for index in 0..<source.count {
                    if let row = source[index] { onVisit?(index, row) }
                }
            }
            return try forward.forwardBlock(
                tokenIds: Array(promptIds.prefix(count)), startingAt: 0
            )
        }

        // A chunk of ONE: bit-identical, and it isolates the visit's own
        // encoding from the cross-position logic.
        let singleWalk = try run(chunked: false, count: 1)
        let singleChunk = try run(chunked: true, count: 1)
        XCTAssertEqual(singleChunk.count, 1, "the chunk answered its position")
        if let expected = singleWalk.first, let actual = singleChunk.first {
            print(String(
                format: "\u{1F50E} [inkling2 chunk] count 1: logits rel %.3e",
                worst(actual, expected)
            ))
            XCTAssertLessThanOrEqual(
                worst(actual, expected), 1e-6,
                "a chunk of one is the per-position loop"
            )
        }

        // Visit by visit on that same position, which localizes a difference to
        // the first visit that has one instead of to "the graph".
        var walkVisits: [Int: [Float]] = [:]
        _ = try run(chunked: false, count: 1) { index, row in walkVisits[index] = row }
        var chunkVisits: [Int: [Float]] = [:]
        _ = try run(chunked: true, count: 1) { index, row in chunkVisits[index] = row }
        var worstVisit: (index: Int, relative: Float) = (-1, 0)
        var movedVisits: [Int] = []
        for index in 0..<walkVisits.count {
            guard let expected = walkVisits[index], let actual = chunkVisits[index] else {
                XCTFail("visit \(index) missing from one arm")
                continue
            }
            let error = worst(actual, expected)
            if error > 1e-4 { movedVisits.append(index) }
            if error > worstVisit.relative { worstVisit = (index, error) }
        }
        print(String(
            format: "\u{1F50E} [inkling2 chunk] visits: %d walked, %d chunked, "
                + "worst %d at %.3e",
            walkVisits.count, chunkVisits.count, worstVisit.index, worstVisit.relative
        ))
        XCTAssertEqual(movedVisits, [], "a visit's running hidden moved")

        // The whole prompt, every position: the answer gate.
        let positions = min(promptIds.count, 32)
        let walk = try run(chunked: false, count: positions)
        let chunk = try run(chunked: true, count: positions)
        XCTAssertEqual(chunk.count, walk.count, "the chunk answered every position")
        var worstOverall: Float = 0
        var moved: [Int] = []
        for position in 0..<min(walk.count, chunk.count) {
            let expected = walk[position]
            let actual = chunk[position]
            worstOverall = max(worstOverall, worst(actual, expected))
            let expectedTop = expected.indices.max { expected[$0] < expected[$1] }
            let actualTop = actual.indices.max { actual[$0] < actual[$1] }
            if expectedTop != actualTop { moved.append(position) }
            print(String(
                format: "\u{1F50E} [inkling2 chunk] position %2d: logits rel %.3e, top %d/%d",
                position, worst(actual, expected), expectedTop ?? -1, actualTop ?? -1
            ))
        }
        print(String(
            format: "\u{1F50E} [inkling2 chunk] %d positions: worst logits rel %.3e, %d moved",
            positions, worstOverall, moved.count
        ))
        XCTAssertLessThanOrEqual(
            worstOverall, 1e-2,
            "the chunk driver's logits against the per-position walk"
        )
        XCTAssertEqual(moved, [], "a greedy token moved between the chunk and the walk")
        withExtendedLifetime(engine) {}
    }

    /// What a chunk driver is worth to a prefill, at a length a turn reaches.
    ///
    /// The two arms are the same shards, the same stream and the same whole-set
    /// arena, each with its own executor and sequence, rotated over rounds with
    /// the first discarded (`#53`'s rule): the per-position loop slice 67 left,
    /// and the chunk of eight slice 69 builds. Both ask only the LAST position
    /// for logits (`forwardPrefill`), which is what a turn does.
    ///
    /// Opt-in behind `/tmp/dynamoe_inkling2_prefill_chunk` (~5 min at `-O` for
    /// the default 32 positions and four rounds).
    func testWhatAChunkDriverIsWorthToAPrefill() throws {
        guard FileManager.default.fileExists(
            atPath: "/tmp/dynamoe_inkling2_prefill_chunk"
        ) else {
            throw XCTSkip("enable /tmp/dynamoe_inkling2_prefill_chunk")
        }
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let prompt = try Inkling2Prompt().render(
            turns: [
                .system("You are a helpful assistant."),
                .user([.text("Name the capital of France, then the capital of Japan.")])
            ],
            effort: 0, tools: []
        )
        let promptIds = try tokenizer.encode(text: prompt).map { Int($0) }
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let (device, library, queue) = try environment()
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        // The stream repeats the prompt so a 32-position arm is long enough for
        // the chunk's own amortization to show; the KV ring is what a longer one
        // would grow.
        var stream = promptIds
        while stream.count < 64 { stream.append(contentsOf: promptIds) }
        let positions = 32
        let ids = Array(stream.prefix(positions))

        func time(_ chunked: Bool) throws -> (seconds: Double, logits: [Float]) {
            let forward = try Inkling2CPUForward(config: config, weights: source)
            let weights = try Inkling2DeviceWeights(
                config: config, catalog: catalog, shardBuffers: shardBuffers,
                fileOrigins: InferenceEngine.shardFileOrigins(
                    original: rawSummary, segmented: summary
                )
            )
            let metal = try Inkling2MetalForward(
                device: device, library: library, queue: queue,
                weights: weights, host: forward
            )
            let workspace = try Inkling2DeviceWorkspace(
                device: device, config: config, stagedPositions: 2_048
            )
            let line = try inkling2InstallExpertArenas(
                executor: metal, weights: weights, summary: summary, snapshot: snapshot,
                config: config, catalog: catalog, positions: 2_048
            )
            XCTAssertFalse(line.contains("no arena"), line)
            defer { metal.removeExpertArena() }
            forward.positionsRunner = { embeddings, blockPositions, wants in
                try metal.runPositions(
                    embeddings: embeddings, positions: blockPositions,
                    workspace: workspace, storage: .float32, wantsOutput: wants
                )
            }
            forward.headRunner = {
                try metal.headLogits(hidden: $0, workspace: workspace)
            }
            let previous = Inkling2MetalForward.batchesPrefillProjections
            Inkling2MetalForward.batchesPrefillProjections = chunked
            defer { Inkling2MetalForward.batchesPrefillProjections = previous }
            let began = DispatchTime.now().uptimeNanoseconds
            let logits = try forward.forwardPrefill(tokenIds: ids, startingAt: 0)
            let ended = DispatchTime.now().uptimeNanoseconds
            return (Double(ended - began) / 1e9, logits)
        }

        let rounds = 4
        var rows: [(walk: Double, chunk: Double)] = []
        for round in 0..<rounds {
            // The arm order rotates every round so neither one always pays the
            // cold arena first.
            let walk: Double
            let chunk: Double
            if round % 2 == 0 {
                walk = try time(false).seconds
                chunk = try time(true).seconds
            } else {
                chunk = try time(true).seconds
                walk = try time(false).seconds
            }
            rows.append((walk: walk, chunk: chunk))
            print(String(
                format: "\u{1F50E} [inkling2 chunk] round %d: walk %.2f ms/position, "
                    + "chunk %.2f ms/position, %.3fx",
                round, walk * 1000 / Double(positions),
                chunk * 1000 / Double(positions), walk / chunk
            ))
        }
        // The MEDIAN of the measured rounds, not the mean: an arm here installs
        // and drops a 14.59 GB expert arena, so a round late in a process meets a
        // machine the earlier ones squeezed, and that round is an artefact of the
        // harness rather than of the arm (slice 53/54's rule, and the same one).
        // Round 0 pays the cold arena and is discarded (`#53`). A round whose
        // walk is more than twice the fastest round's is the HARNESS's own
        // pressure -- each arm installs and drops a 14.59 GB arena, so the last
        // round of a process meets a machine the earlier ones squeezed -- and it
        // is dropped by that rule rather than by picking a favourite.
        let fresh = Array(rows.dropFirst())
        let fastest = fresh.map(\.walk).min() ?? 0
        let measured = fresh.filter { $0.walk <= 2 * fastest }
        let dropped = fresh.count - measured.count
        let ratios = measured.map { $0.walk / $0.chunk }.sorted()
        let walkTimes = measured.map(\.walk).sorted()
        let chunkTimes = measured.map(\.chunk).sorted()
        let median = { (values: [Double]) -> Double in
            values[values.count / 2]
        }
        let wins = ratios.filter { $0 > 1 }.count
        print(String(
            format: "\u{1F50E} [inkling2 chunk] %d positions, %d measured rounds: "
                + "walk median %.2f, chunk median %.2f ms/position, ratio median %.3fx "
                + "(range %.3f-%.3f), chunk faster in %d of %d (%d dropped as pressure)",
            positions, measured.count,
            median(walkTimes) * 1000 / Double(positions),
            median(chunkTimes) * 1000 / Double(positions),
            median(ratios), ratios.first ?? 0, ratios.last ?? 0,
            wins, ratios.count, dropped
        ))
        XCTAssertGreaterThan(
            median(ratios), 1,
            "the chunk driver has to be the faster arm at the median round"
        )
        withExtendedLifetime(engine) {}
    }

    /// What a route-slot mixture would actually share, priced at a real chunk.
    ///
    /// The bound slice 64 recorded -- 19.4% of a chunk's expert reads land on an
    /// expert another position of the block already read -- was arithmetic on a
    /// birthday-problem expectation (top-8 of 128, eight positions, uniform
    /// routing), and slice 66 then halved the leg it was a share of, so the 7.9%
    /// it wrote down is stale in both directions. Two facts decide whether a
    /// build can take it:
    ///
    ///   1. how many DISTINCT experts a real chunk's routing addresses, which is
    ///      the checkpoint's own routing and not an expectation; and
    ///   2. what one expert read costs once the surrounding traffic has emptied
    ///      the caches, which is the slope of a sweep over the number of distinct
    ///      experts with the read count HELD AT 64.
    ///
    /// The price of perfect sharing is then `(64 - distinct) x slope`, and the
    /// natural arm is what tests the sweep's model: if routing to ~51.6 distinct
    /// experts costs what routing to 64 costs, the duplicate reads are paid in
    /// full and grouping can take them; if it costs what a 51.6-distinct
    /// synthetic routing costs, the duplicates were already served by cache and
    /// the build is worth nothing.
    ///
    /// The synthetic mapping is `(i * 17) % distinct` over the chunk's 64 reads
    /// (`i = position * 8 + route`). 17 is coprime with every distinct count
    /// here, so each arm addresses EXACTLY that many experts, and the mapping
    /// spreads a duplicate across positions rather than stacking it inside one.
    ///
    /// Every arm runs the shipped per-position mixture (`encodePlannedMixture`,
    /// four dispatches, whole-set arena) at per-VISIT commit granularity, so the
    /// commit overhead is identical in every arm and cancels out of the slope.
    /// The absolute is therefore the serialized mixture leg and not a production
    /// position -- production overlaps it with the next visit's dense work.
    ///
    /// Opt-in behind `/tmp/dynamoe_inkling2_mixture_union` (~1 min at `-O`).
    func testWhatTheMixturesExpertUnionIsWorthAtARealChunk() throws {
        guard FileManager.default.fileExists(
            atPath: "/tmp/dynamoe_inkling2_mixture_union"
        ) else {
            throw XCTSkip("enable /tmp/dynamoe_inkling2_mixture_union")
        }
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let prompt = try Inkling2Prompt().render(
            turns: [
                .system("You are a helpful assistant."),
                .user([.text("Name the capital of France, then the capital of Japan.")])
            ],
            effort: 0, tools: []
        )
        let promptIds = try tokenizer.encode(text: prompt).map { Int($0) }
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let (device, library, queue) = try environment()
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let forward = try Inkling2CPUForward(config: config, weights: source)
        let weights = try Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(
                original: rawSummary, segmented: summary
            )
        )
        let metal = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: weights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: 2_048
        )
        let line = try inkling2InstallExpertArenas(
            executor: metal, weights: weights, summary: summary, snapshot: snapshot,
            config: config, catalog: catalog, positions: 2_048
        )
        XCTAssertFalse(line.contains("no arena"), line)
        defer { metal.removeExpertArena() }
        forward.positionsRunner = { embeddings, blockPositions, wants in
            try metal.runPositions(
                embeddings: embeddings, positions: blockPositions,
                workspace: workspace, storage: .float32, wantsOutput: wants
            )
        }
        forward.headRunner = {
            try metal.headLogits(hidden: $0, workspace: workspace)
        }
        let topK = config.numExpertsPerToken
        let hiddenWidth = config.hiddenSize
        let positions = Inkling2ChunkScratch.slots
        let reads = positions * topK

        // 1. One eight-position chunk through the SHIPPED driver, capturing the
        //    routing that path never shows the host.
        var stream = promptIds
        while stream.count < positions * 2 { stream.append(contentsOf: promptIds) }
        let ids = Array(stream.prefix(positions))
        let previous = Inkling2MetalForward.batchesPrefillProjections
        Inkling2MetalForward.batchesPrefillProjections = true
        metal.recordsChunkRouting = true
        defer {
            Inkling2MetalForward.batchesPrefillProjections = previous
            metal.recordsChunkRouting = false
        }
        _ = try forward.forwardPrefill(tokenIds: ids, startingAt: 0)
        let captured = metal.chunkRouting
        let visits = forward.plan.sorted { $0.cacheSlot < $1.cacheSlot }
        XCTAssertEqual(
            captured.count, visits.count,
            "every visit's routing has to be captured, or the natural arm is partial"
        )
        var distinctPerVisit: [Int] = []
        for visit in visits {
            guard let selection = captured[visit.cacheSlot] else { continue }
            XCTAssertEqual(selection.count, positions, "one selection per position")
            XCTAssertEqual(selection[0].count, topK, "one selection per route")
            distinctPerVisit.append(Set(selection.flatMap { $0 }).count)
        }
        XCTAssertEqual(distinctPerVisit.count, visits.count)
        let distinctMean = Double(distinctPerVisit.reduce(0, +))
            / Double(distinctPerVisit.count)

        // 2. The arms: eight synthetic distinct counts and the real routing, all
        //    with the same 64 reads per visit.
        let workspaces = [workspace]
            + (try metal.chunkPartners(count: positions - 1, storage: .float32))
                .map(\.workspace)
        XCTAssertEqual(workspaces.count, positions)
        for (slot, row) in workspaces.enumerated() {
            let values = row.attentionInput.contents()
                .bindMemory(to: Float.self, capacity: hiddenWidth)
            for index in 0..<hiddenWidth {
                values[index] = Float((index + slot) % 7) * 0.01
            }
        }

        func write(_ selection: (Int) -> Int) {
            for (slot, row) in workspaces.enumerated() {
                let indices = row.routeIndices.contents()
                    .bindMemory(to: UInt32.self, capacity: topK)
                let routeWeights = row.routeWeights.contents()
                    .bindMemory(to: Float.self, capacity: topK)
                for route in 0..<topK {
                    indices[route] = UInt32(selection(slot * topK + route))
                    routeWeights[route] = 1 / Float(topK)
                }
            }
        }

        func timeArm() throws -> Double {
            let began = DispatchTime.now().uptimeNanoseconds
            for visit in visits {
                guard let resolved = try metal.mixtureTable(layer: visit.physicalLayer) else {
                    throw Inkling2ForwardError.unsupported(
                        "no whole-set arena for layer \(visit.physicalLayer)"
                    )
                }
                guard let command = queue.makeCommandBuffer(),
                      let encoder = command.makeComputeCommandEncoder() else {
                    throw Inkling2ForwardError.unsupported("could not make a command buffer")
                }
                let arena = metal.scalarArena()
                let state = forward.states[visit.cacheSlot]
                for row in workspaces {
                    _ = try metal.encodePlannedMixture(
                        encoder: encoder, layer: visit.physicalLayer, state: state,
                        installed: resolved.installed, table: resolved.buffer,
                        addsFoldedResidual: true, workspace: row, arena: arena
                    )
                }
                encoder.endEncoding()
                command.commit()
                command.waitUntilCompleted()
                if let error = command.error { throw error }
                arena.clear()
            }
            let ended = DispatchTime.now().uptimeNanoseconds
            return Double(ended - began) / 1e9
        }

        /// The natural arm's routing is a different selection per visit, so its
        /// write has to sit inside the visit loop -- which `timeArm` cannot do
        /// because its write happens once. The commit granularity is identical,
        /// so the two are comparable. `kernel` swaps the decode for one of
        /// slice 71's lookups, which return the model's own answer.
        func timeNatural(_ kernel: String? = nil) throws -> Double {
            let previous = Inkling2ExpertRowDispatch.plannedRoutesKernelOverride
            if let kernel {
                Inkling2ExpertRowDispatch.plannedRoutesKernelOverride = kernel
            }
            defer { Inkling2ExpertRowDispatch.plannedRoutesKernelOverride = previous }
            let began = DispatchTime.now().uptimeNanoseconds
            for visit in visits {
                guard let selection = captured[visit.cacheSlot],
                      let resolved = try metal.mixtureTable(layer: visit.physicalLayer) else {
                    throw Inkling2ForwardError.unsupported(
                        "no whole-set arena for layer \(visit.physicalLayer)"
                    )
                }
                write { selection[$0 / topK][$0 % topK] }
                guard let command = queue.makeCommandBuffer(),
                      let encoder = command.makeComputeCommandEncoder() else {
                    throw Inkling2ForwardError.unsupported("could not make a command buffer")
                }
                let arena = metal.scalarArena()
                let state = forward.states[visit.cacheSlot]
                for row in workspaces {
                    _ = try metal.encodePlannedMixture(
                        encoder: encoder, layer: visit.physicalLayer, state: state,
                        installed: resolved.installed, table: resolved.buffer,
                        addsFoldedResidual: true, workspace: row, arena: arena
                    )
                }
                encoder.endEncoding()
                command.commit()
                command.waitUntilCompleted()
                if let error = command.error { throw error }
                arena.clear()
            }
            let ended = DispatchTime.now().uptimeNanoseconds
            return Double(ended - began) / 1e9
        }

        let distinctValues = [8, 16, 24, 32, 40, 48, 56, 64]
        var sweep: [Int: [Double]] = [:]
        var natural: [Double] = []
        var noDecode: [Double] = []
        var noLoad: [Double] = []
        var pairTable: [Double] = []
        var singleTable: [Double] = []
        var folded: [Double] = []
        var laneTable: [Double] = []
        var regTable: [Double] = []

        // The two ablations run on the same 64-distinct routing as the last
        // sweep arm, so they are comparable to it cell for cell. Their OUTPUT is
        // not the model's -- one reads a bit pattern where the E2M1 value was,
        // the other does not read the weight at all -- so only a timing arm may
        // use them.
        func timeAblation(_ name: String) throws -> Double {
            let previous = Inkling2ExpertRowDispatch.plannedRoutesKernelOverride
            Inkling2ExpertRowDispatch.plannedRoutesKernelOverride = name
            defer { Inkling2ExpertRowDispatch.plannedRoutesKernelOverride = previous }
            return try timeArm()
        }
        // Every baseline arm is the ARITHMETIC decode, which is what slices 64-70
        // measured; slice 71 shipped the lookup, so the production name is no
        // longer the reference this probe's labels mean.
        let arithmetic = Inkling2ExpertRowDispatch.arithmeticPlannedRoutesKernelName
        Inkling2ExpertRowDispatch.plannedRoutesKernelOverride = arithmetic
        defer { Inkling2ExpertRowDispatch.plannedRoutesKernelOverride = nil }

        // One discarded warm-up round, then three measured rounds with the arm
        // order reversed on alternate rounds, so neither end of the sweep always
        // pays the cold page cache (`#53`'s rule, the same one).
        for round in 0...3 {
            var order = Array(0..<distinctValues.count)
            if round % 2 == 1 { order.reverse() }
            for arm in order {
                let distinct = distinctValues[arm]
                write { ($0 * 17) % distinct }
                let seconds = try timeArm()
                if round > 0 { sweep[distinct, default: []].append(seconds) }
            }
            let seconds = try timeNatural()
            if round > 0 { natural.append(seconds) }
            // Slice 71's two lookups and slice 72's two candidates, on the
            // natural routing -- the price that matters, since they compute the
            // model's own answer. The ORDER reverses with the round for the same
            // reason the sweep's does: slice 71's two forms swapped places
            // between processes while both were cheaper than the arithmetic, so
            // a rank inside one round is not a result.
            let decodes: [String] = [
                Inkling2ExpertRowDispatch.pairTablePlannedRoutesKernelName,
                Inkling2ExpertRowDispatch.singleTablePlannedRoutesKernelName,
                Inkling2ExpertRowDispatch.foldedPlannedRoutesKernelName,
                Inkling2ExpertRowDispatch.laneTablePlannedRoutesKernelName,
                Inkling2ExpertRowDispatch.regTablePlannedRoutesKernelName
            ]
            var decodeTimes: [String: Double] = [:]
            for name in (round % 2 == 1 ? decodes.reversed() : decodes) {
                decodeTimes[name] = try timeNatural(name)
            }
            let pairs = decodeTimes[
                Inkling2ExpertRowDispatch.pairTablePlannedRoutesKernelName
            ] ?? 0
            let singles = decodeTimes[
                Inkling2ExpertRowDispatch.singleTablePlannedRoutesKernelName
            ] ?? 0
            if round > 0 {
                pairTable.append(pairs)
                singleTable.append(singles)
                folded.append(decodeTimes[
                    Inkling2ExpertRowDispatch.foldedPlannedRoutesKernelName
                ] ?? 0)
                laneTable.append(decodeTimes[
                    Inkling2ExpertRowDispatch.laneTablePlannedRoutesKernelName
                ] ?? 0)
                regTable.append(decodeTimes[
                    Inkling2ExpertRowDispatch.regTablePlannedRoutesKernelName
                ] ?? 0)
            }
            write { ($0 * 17) % 64 }
            let withoutDecode = try timeAblation(
                Inkling2ExpertRowDispatch.noDecodePlannedRoutesKernelName
            )
            let withoutLoad = try timeAblation(
                Inkling2ExpertRowDispatch.noLoadPlannedRoutesKernelName
            )
            if round > 0 {
                noDecode.append(withoutDecode)
                noLoad.append(withoutLoad)
            }
        }

        func median(_ values: [Double]) -> Double {
            let sorted = values.sorted()
            return sorted[sorted.count / 2]
        }
        let perVisit = { (seconds: Double) -> Double in
            seconds * 1000 / Double(visits.count)
        }
        var points: [(distinct: Double, ms: Double)] = []
        print("\u{1F50E} [inkling2 union] \(positions) positions, \(reads) reads a visit, "
            + "\(visits.count) visits; natural routing is "
            + String(format: "%.1f", distinctMean)
            + " distinct (min \(distinctPerVisit.min() ?? 0), max \(distinctPerVisit.max() ?? 0))")
        for distinct in distinctValues {
            let ms = perVisit(median(sweep[distinct] ?? [0]))
            points.append((Double(distinct), ms))
            print("\u{1F50E} [inkling2 union] distinct \(distinct): "
                + String(format: "%.3f ms a visit", ms))
        }
        let naturalMs = perVisit(median(natural))
        let unsharedMs = perVisit(median(sweep[64] ?? [0]))
        print("\u{1F50E} [inkling2 union] natural: "
            + String(format: "%.3f ms a visit", naturalMs))

        // The least-squares slope IS the marginal cost of one distinct expert
        // read at this cache state.
        let meanDistinct = points.map(\.distinct).reduce(0, +) / Double(points.count)
        let meanMs = points.map(\.ms).reduce(0, +) / Double(points.count)
        var covariance = 0.0
        var variance = 0.0
        for point in points {
            covariance += (point.distinct - meanDistinct) * (point.ms - meanMs)
            variance += (point.distinct - meanDistinct) * (point.distinct - meanDistinct)
        }
        let slope = covariance / variance
        let intercept = meanMs - slope * meanDistinct
        let saving = (Double(reads) - distinctMean) * slope
        let modelled = intercept + slope * distinctMean
        print("\u{1F50E} [inkling2 union] slope "
            + String(format: "%.4f ms a distinct expert, intercept %.3f ms", slope, intercept))
        print("\u{1F50E} [inkling2 union] perfect sharing is worth "
            + String(format: "%.3f ms of a %.3f ms visit (%.1f%%), %.2f ms a position",
                     saving, naturalMs, 100 * saving / max(naturalMs, 1e-9),
                     saving * 48))
        // The model the price rests on: a duplicate read has to cost what a
        // distinct one does. If the natural arm sits near what the sweep
        // predicts at its OWN distinct count instead of near the unshared arm,
        // the duplicates were cache hits and the build is worth nothing.
        print("\u{1F50E} [inkling2 union] the model: natural "
            + String(format: "%.3f, modelled at its own count %.3f, unshared %.3f -- "
                + "%.0f%% of the duplicate cost is real",
                naturalMs, modelled, unsharedMs,
                100 * (naturalMs - modelled) / max(unsharedMs - modelled, 1e-9)))
        // What the leg IS bound by, from the two ablations at the same 64-distinct
        // routing: the E2M1 decode, the weight load, and the rest.
        let noDecodeMs = perVisit(median(noDecode))
        let noLoadMs = perVisit(median(noLoad))
        print("\u{1F50E} [inkling2 union] the ablations: shipped "
            + String(format: "%.3f, decode removed %.3f, weight load removed %.3f "
                + "-- decode %.0f%%, weight load %.0f%%, the rest %.0f%% of the leg",
                unsharedMs, noDecodeMs, noLoadMs,
                100 * (unsharedMs - noDecodeMs) / max(unsharedMs, 1e-9),
                100 * (noDecodeMs - noLoadMs) / max(unsharedMs, 1e-9),
                100 * noLoadMs / max(unsharedMs, 1e-9)))
        XCTAssertLessThan(
            abs(slope), 0.01,
            "the leg has to be FLAT in the distinct count for the union to be void"
        )
        XCTAssertLessThan(
            noLoadMs, unsharedMs,
            "the ablations have to be dispatched, or the override seam did not take"
        )
        // Slice 71's lookups, against the arithmetic on the same natural routing.
        let pairMs = perVisit(median(pairTable))
        let singleMs = perVisit(median(singleTable))
        print("\u{1F50E} [inkling2 union] the lookups: arithmetic "
            + String(format: "%.3f, pair table %.3f (%.3fx), single table %.3f (%.3fx)",
                naturalMs, pairMs, naturalMs / max(pairMs, 1e-9),
                singleMs, naturalMs / max(singleMs, 1e-9)))
        XCTAssertLessThan(
            min(pairMs, singleMs), naturalMs,
            "a lookup has to be cheaper than the arithmetic decode, or the table is not read"
        )
        // Slice 72's two candidates against the same arithmetic baseline.
        let foldedMs = perVisit(median(folded))
        let laneMs = perVisit(median(laneTable))
        print("\u{1F50E} [inkling2 union] slice 72's decodes: arithmetic "
            + String(format: "%.3f, folded %.3f (%.3fx), lane table %.3f (%.3fx), "
                + "single table %.3f (%.3fx), floor %.3f",
                naturalMs, foldedMs, naturalMs / max(foldedMs, 1e-9),
                laneMs, naturalMs / max(laneMs, 1e-9),
                singleMs, naturalMs / max(singleMs, 1e-9), noDecodeMs))
        // Both arms are pinned to the FLOOR rather than to the direction the
        // hypothesis wants: a decode that is more than the decode-free arm
        // proves the arm ran, and a decode that is slower than the arithmetic
        // is a reading the record has to carry, not a crash (`#70`'s lesson).
        XCTAssertGreaterThan(
            min(foldedMs, laneMs), noDecodeMs,
            "the candidate arms have to be ABOVE the decode-free floor, or they did not run"
        )
        // Slice 73's third address space for the same sixteen values. It is
        // anchored to the floor for the same reason and compared against BOTH
        // the threadgroup table (what it would replace) and the arithmetic (the
        // reference every arm on this probe is quoted against).
        let regMs = perVisit(median(regTable))
        print("\u{1F50E} [inkling2 union] slice 73's register table: arithmetic "
            + String(format: "%.3f, lane table %.3f (%.3fx), register table %.3f "
                + "(%.3fx of arithmetic, %.3fx of the lane table), floor %.3f",
                naturalMs, laneMs, naturalMs / max(laneMs, 1e-9),
                regMs, naturalMs / max(regMs, 1e-9),
                laneMs / max(regMs, 1e-9), noDecodeMs))
        XCTAssertGreaterThan(
            regMs, noDecodeMs,
            "the register table has to be ABOVE the decode-free floor, or it did not run"
        )
        XCTAssertLessThan(
            noDecodeMs, unsharedMs, "the floor arm itself has to be dispatched"
        )
        withExtendedLifetime(engine) {}
    }

    /// What a prefill chunk pays for the logits it does not return, and which
    /// visit order is cheaper at a chunk.
    ///
    /// Three arms over the same shards, the same stream and the same whole-set
    /// arena, rotated over rounds with the first discarded (`#53`'s rule): the
    /// block form asking every position for logits (what shipped through slice
    /// 49), the prefill form asking only the last (slice 50), and the
    /// visit-major block from before slice 49's position loop. The arena's
    /// counters are printed and compared because a fill difference would be the
    /// one thing that makes the arms incomparable -- the install is whole-set,
    /// so the expectation is the same bytes in all three.
    ///
    /// The position-by-position comparison is NOT opt-in: it is the check that
    /// caught the convolution mirror being read past its ring, which no
    /// two-position parity case could see (`sconv_kernel_size` is 4, so the
    /// first wrapped read is position 4). The timing arms are, behind
    /// `/tmp/dynamoe_inkling2_prefill_form` (~30 s at `-O`).
    func testWhatAPrefillChunkPaysForItsLogits() throws {
        let timing = FileManager.default.fileExists(
            atPath: "/tmp/dynamoe_inkling2_prefill_form"
        )
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let seed = try tokenizer.encode(
            text: "The quick brown fox jumps over the lazy dog, and the dog does not mind it at all."
        ).map { Int($0) }
        let positions = 32
        let ids = (0..<positions).map { seed[$0 % seed.count] }

        let forward = try Inkling2CPUForward(
            config: config, weights: source,
            options: Inkling2ForwardOptions(maxPositions: positions, kvStorage: .float32)
        )
        let weights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let executor = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: weights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: positions, storage: .float32
        )
        defer {
            forward.visitRunner = nil
            forward.positionRunner = nil
            forward.headRunner = nil
            executor.removeExpertArena()
        }
        let arenaLine = try inkling2InstallExpertArenas(
            executor: executor, weights: weights, summary: summary,
            snapshot: snapshot, config: config, catalog: catalog,
            positions: positions, kvElementBytes: Inkling2KVStorage.float32.bytesPerElement
        )
        XCTAssertFalse(arenaLine.contains("no arena"), arenaLine)
        print("\u{1F50E} [inkling2 prefill] arena: " + arenaLine)

        let visitRunner: Inkling2CPUForward.VisitRunner = {
            layer, pass, hidden, blockStates, messages, position in
            try executor.runVisit(
                layer: layer, pass: pass, hidden: hidden, blockStates: &blockStates,
                messages: messages, position: position, workspace: workspace
            )
        }
        let positionRunner: Inkling2CPUForward.PositionRunner = { position, embedding in
            try executor.runPosition(embedding, position: position, workspace: workspace)
        }
        forward.headRunner = { hidden in
            try executor.headLogits(hidden: hidden, workspace: workspace)
        }

        enum Arm: String, CaseIterable {
            case fullBlock, lastOnly, visitMajor
        }

        func merged() -> Inkling2ArenaCounters {
            Inkling2ArenaCounters.merged(executor.arenaStatistics)
        }
        func run(_ arm: Arm) throws -> (
            seconds: Double, rows: [Int: [Float]], counters: Inkling2ArenaCounters
        ) {
            forward.reset()
            forward.visitRunner = arm == .visitMajor ? visitRunner : nil
            forward.positionRunner = arm == .visitMajor ? nil : positionRunner
            var rows: [Int: [Float]] = [:]
            let before = merged()
            let began = DispatchTime.now().uptimeNanoseconds
            var start = 0
            while start < ids.count {
                let end = min(start + 8, ids.count)
                let chunk = Array(ids[start..<end])
                if arm == .lastOnly {
                    rows[end - 1] = try forward.forwardPrefillRecording(
                        tokenIds: chunk, startingAt: start
                    )
                } else {
                    rows[end - 1] = try forward.forwardBlockRecording(
                        tokenIds: chunk, startingAt: start
                    ).last ?? []
                }
                start = end
            }
            let seconds = Double(DispatchTime.now().uptimeNanoseconds - began) / 1e9
            XCTAssertEqual(forward.storedPositions, ids.count, "\(arm.rawValue) commits the block")
            let after = merged()
            var delta = Inkling2ArenaCounters()
            delta.hits = after.hits - before.hits
            delta.misses = after.misses - before.misses
            delta.evictions = after.evictions - before.evictions
            delta.bytesRead = after.bytesRead &- before.bytesRead
            return (seconds, rows, delta)
        }

        // Before the timing: WHERE the two paths part, position by position.
        // Chunks of ONE make every position's row readable, so a divergence is
        // pinned to the first position that has it rather than to a chunk end.
        func prefixRows(_ arm: Arm, count: Int) throws -> [[Float]] {
            forward.reset()
            forward.visitRunner = arm == .visitMajor ? visitRunner : nil
            forward.positionRunner = arm == .visitMajor ? nil : positionRunner
            var rows: [[Float]] = []
            for position in 0..<count {
                let chunk = [ids[position]]
                if arm == .lastOnly {
                    rows.append(try forward.forwardPrefillRecording(tokenIds: chunk, startingAt: position))
                } else {
                    rows.append(
                        try forward.forwardBlockRecording(tokenIds: chunk, startingAt: position).last ?? []
                    )
                }
            }
            return rows
        }
        func relative(_ actual: [Float], _ reference: [Float]) -> Float {
            guard actual.count == reference.count, !actual.isEmpty else { return .infinity }
            var scale: Float = 0
            var maximum: Float = 0
            for index in 0..<actual.count {
                scale = max(scale, abs(reference[index]))
                maximum = max(maximum, abs(actual[index] - reference[index]))
            }
            return scale > 0 ? maximum / scale : maximum
        }
        do {
            let walkRows = try runOnLargeStack { () -> Result<[[Float]], Error> in
                do { return .success(try prefixRows(.visitMajor, count: 8)) } catch { return .failure(error) }
            }.get()
            let loopRows = try runOnLargeStack { () -> Result<[[Float]], Error> in
                do { return .success(try prefixRows(.lastOnly, count: 8)) } catch { return .failure(error) }
            }.get()
            let loopAgain = try runOnLargeStack { () -> Result<[[Float]], Error> in
                do { return .success(try prefixRows(.lastOnly, count: 8)) } catch { return .failure(error) }
            }.get()
            for position in 0..<8 {
                let fromWalk = relative(loopRows[position], walkRows[position])
                let fromLoop = relative(loopAgain[position], loopRows[position])
                print(String(
                    format: "\u{1F50E} [inkling2 prefill] position %d: loop %.3e from the walk, "
                        + "loop again %.3e from the loop",
                    position, fromWalk, fromLoop
                ))
                // The bar is the parity case's own: a commit boundary and a
                // history rotation are not arithmetic.
                XCTAssertLessThanOrEqual(
                    fromWalk, 1e-5, "the loop at position \(position) against the walk"
                )
                XCTAssertEqual(fromLoop, 0, "the loop at position \(position) is not repeatable")
            }
        }
        guard timing else {
            print(
                "\u{1F50E} [inkling2 prefill] timing arms skipped: "
                    + "touch /tmp/dynamoe_inkling2_prefill_form"
            )
            withExtendedLifetime(engine) {}
            return
        }

        var samples: [Arm: [Double]] = [:]
        var rowsByArm: [Arm: [Int: [Float]]] = [:]
        var countersByArm: [Arm: Inkling2ArenaCounters] = [:]
        let rounds = 3
        for round in 0..<rounds {
            let rotated = (0..<Arm.allCases.count).map {
                Arm.allCases[($0 + round) % Arm.allCases.count]
            }
            for arm in rotated {
                // The block driver is deeper than a worker thread's stack
                // (AGENTS.md records the SIGBUS), so it runs on the large one.
                let result = runOnLargeStack {
                    () -> Result<
                        (seconds: Double, rows: [Int: [Float]], counters: Inkling2ArenaCounters),
                        Error
                    > in
                    do { return .success(try run(arm)) } catch { return .failure(error) }
                }
                let measured = try result.get()
                if round > 0 { samples[arm, default: []].append(measured.seconds) }
                rowsByArm[arm] = measured.rows
                countersByArm[arm] = measured.counters
                print(String(
                    format: "\u{1F50E} [inkling2 prefill] round %d %@: %.1f ms/position, "
                        + "%d hit(s), %d miss(es), %llu B",
                    round, arm.rawValue, measured.seconds * 1_000 / Double(positions),
                    measured.counters.hits, measured.counters.misses, measured.counters.bytesRead
                ))
                // Repeatability control: the same arm twice in a row must return
                // the same rows, or a cross-arm comparison means nothing. Billed
                // per chunk so a divergence is LOCALISED to the chunk it starts
                // in, which is what says whether the first position, the first
                // continuation, or the whole loop is wrong.
                let repeated = try runOnLargeStack {
                    () -> Result<
                        (seconds: Double, rows: [Int: [Float]], counters: Inkling2ArenaCounters),
                        Error
                    > in
                    do { return .success(try run(arm)) } catch { return .failure(error) }
                }.get()
                var drifts: [String] = []
                var worstDrift: Float = 0
                for position in measured.rows.keys.sorted() {
                    let a = measured.rows[position] ?? []
                    let b = repeated.rows[position] ?? []
                    let drift = zip(a, b).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
                    worstDrift = max(worstDrift, drift)
                    drifts.append(String(format: "%d:%.3g", position, drift))
                }
                print(String(
                    format: "\u{1F50E} [inkling2 prefill] round %d %@ repeat: %@ (worst %.3g), "
                        + "%.1f ms/position",
                    round, arm.rawValue, drifts.joined(separator: " "), worstDrift,
                    repeated.seconds * 1_000 / Double(positions)
                ))
                if arm != .visitMajor {
                    XCTAssertEqual(
                        worstDrift, 0,
                        "\(arm.rawValue) is not repeatable in round \(round)"
                    )
                }
            }
        }
        func mean(_ arm: Arm) -> Double {
            let measured = samples[arm] ?? []
            return measured.isEmpty ? .infinity : measured.reduce(0, +) / Double(measured.count)
        }
        for arm in Arm.allCases {
            print(String(
                format: "\u{1F50E} [inkling2 prefill] mean %@: %.1f ms/position",
                arm.rawValue, mean(arm) * 1_000 / Double(positions)
            ))
        }
        print(String(
            format: "\u{1F50E} [inkling2 prefill] fullBlock/lastOnly %.3f, visitMajor/lastOnly %.3f",
            mean(.fullBlock) / mean(.lastOnly), mean(.visitMajor) / mean(.lastOnly)
        ))

        let reference = try XCTUnwrap(countersByArm[.lastOnly])
        for arm in Arm.allCases {
            let counters = try XCTUnwrap(countersByArm[arm], "\(arm.rawValue) counters")
            print(String(
                format: "\u{1F50E} [inkling2 prefill] %@ last round: %d hit(s), %d miss(es), %llu B",
                arm.rawValue, counters.hits, counters.misses, counters.bytesRead
            ))
            // The control: the install is whole-set, so a fill difference here
            // would mean the arms were not comparing the same work.
            XCTAssertEqual(counters.misses, reference.misses, "\(arm.rawValue) misses")
            XCTAssertEqual(counters.bytesRead, reference.bytesRead, "\(arm.rawValue) bytes")
        }
        // Answer first: skipping seven heads a chunk changes which rows are
        // asked for, never the row that is sampled from.
        let expected = try XCTUnwrap(rowsByArm[.lastOnly])
        func worst(_ actual: [Float], _ reference: [Float]) -> Float {
            guard actual.count == reference.count, !actual.isEmpty else { return .infinity }
            var scale: Float = 0
            var maximum: Float = 0
            for index in 0..<actual.count {
                scale = max(scale, abs(reference[index]))
                maximum = max(maximum, abs(actual[index] - reference[index]))
            }
            return scale > 0 ? maximum / scale : maximum
        }
        for arm in [Arm.fullBlock, .visitMajor] {
            let actual = try XCTUnwrap(rowsByArm[arm])
            for position in expected.keys.sorted() {
                let relative = worst(actual[position] ?? [], expected[position] ?? [])
                print(String(
                    format: "\u{1F50E} [inkling2 prefill] %@ against lastOnly at %d: %.3e",
                    arm.rawValue, position, relative
                ))
                XCTAssertLessThanOrEqual(
                    relative, 1e-5, "\(arm.rawValue) at position \(position)"
                )
            }
        }
        // The direction is the finding. Seven fewer 926 MB reads a chunk cannot
        // be slower, and an equality would say the head was not what a chunk was
        // paying for.
        XCTAssertLessThan(mean(.lastOnly), mean(.fullBlock), "the prefill form's saving")
        withExtendedLifetime(engine) {}
    }

    /// One shard's zero-copy Metal buffer, or nil when the segment cannot be
    /// mapped.
    private func deviceBuffer(_ shard: ShardMetadata, _ pointer: UnsafeMutableRawPointer) -> MTLBuffer? {
        guard let device = MTLCreateSystemDefaultDevice() else { return nil }
        return device.makeBuffer(
            bytesNoCopy: pointer, length: Int(shard.length), options: .storageModeShared, deallocator: nil
        )
    }

    // MARK: The server's text routes

    /// Both API protocols answer a text turn for this family over real HTTP,
    /// non-streaming and streaming, with the terminal frames the protocol
    /// defines.
    ///
    /// The routes are shared with every other family, which is exactly why this
    /// is checked here rather than assumed: the family supplies a forward and a
    /// prompt formatter, and a route that reaches neither -- or that expects a
    /// generic engine path this family refuses -- fails only on a real
    /// checkpoint.
    ///
    /// Opt-in: a host turn is minutes, and four turns is most of an hour.
    /// `touch /tmp/dynamoe_inkling2_server_routes` to run it.
    func testBothProtocolsAnswerTextTurnsOverTheLocalServer() async throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_server_routes"),
            "opt-in server routes; touch /tmp/dynamoe_inkling2_server_routes to run"
        )
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal GPU device") }
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let modelConfig = try XCTUnwrap(ModelConfig.load(from: snapshot))
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let indexed = try engine.getSummary()
        let summary = try InferenceEngine.segmentShardsForMetal(
            indexed, maxBufferLength: UInt64(device.maxBufferLength)
        )
        var buffers: [UInt32: MTLBuffer] = [:]
        for shard in summary.shards {
            let length = Int(shard.length)
            guard length > 0, length <= Int(device.maxBufferLength),
                  let pointer = UnsafeMutableRawPointer(bitPattern: UInt(shard.baseAddress)),
                  let buffer = device.makeBuffer(
                      bytesNoCopy: pointer, length: length, options: .storageModeShared, deallocator: nil
                  ) else { continue }
            buffers[shard.index] = buffer
        }
        CompletionEngine.shared.configure(
            summary: summary, modelConfig: modelConfig, tokenizer: tokenizer,
            shardBuffers: buffers, activeLoadedModelPath: snapshot.path
        )

        let defaults = UserDefaults.standard
        let saved = ["enabled": ServerController.enabledKey, "port": ServerController.portKey,
                     "key": ServerController.apiKeyKey,
                     "capture": ServerRequestLogRecorder.captureBodiesKey].map {
            ($0.value, defaults.object(forKey: $0.value))
        }
        func restore() {
            for (key, value) in saved {
                if let value { defaults.set(value, forKey: key) } else { defaults.removeObject(forKey: key) }
            }
            ServerRequestLogRecorder.shared.useOverrideStore(nil)
            CompletionEngine.shared.configure(
                summary: nil, modelConfig: nil, tokenizer: nil,
                shardBuffers: [:], activeLoadedModelPath: nil
            )
        }
        let port = 8796
        let store = ServerRequestLogStore.inMemory()
        defaults.set(true, forKey: ServerController.enabledKey)
        defaults.set(port, forKey: ServerController.portKey)
        defaults.removeObject(forKey: ServerController.apiKeyKey)
        defaults.set(true, forKey: ServerRequestLogRecorder.captureBodiesKey)
        ServerRequestLogRecorder.shared.useOverrideStore(store)
        if ServerController.shared.isRunning { await ServerController.shared.stop() }
        ServerController.shared.start()
        do {
            let deadline = Date().addingTimeInterval(20)
            var listening = false
            while Date() < deadline {
                if let (_, response) = try? await URLSession.shared.data(
                    from: URL(string: "http://127.0.0.1:\(port)/health")!
                ), (response as? HTTPURLResponse)?.statusCode == 200 {
                    listening = true
                    break
                }
                try await Task.sleep(nanoseconds: 100_000_000)
            }
            try XCTSkipUnless(listening, "the local server never answered /health on port \(port)")

            // One non-streaming OpenAI turn.
            let openAIBody = """
            {"model":"any","max_tokens":2,"messages":[{"role":"user","content":"The capital of France is"}]}
            """
            var openAIRequest = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
            openAIRequest.httpMethod = "POST"
            openAIRequest.setValue("application/json", forHTTPHeaderField: "Content-Type")
            openAIRequest.httpBody = Data(openAIBody.utf8)
            openAIRequest.timeoutInterval = 900
            let (openAIData, openAIResponse) = try await URLSession.shared.data(for: openAIRequest)
            let openAIHTTP = try XCTUnwrap(openAIResponse as? HTTPURLResponse)
            print("🔎 [inkling2 server] openai \(openAIHTTP.statusCode): \(String(decoding: openAIData.prefix(400), as: UTF8.self))")
            XCTAssertEqual(openAIHTTP.statusCode, 200, "the OpenAI route must serve this family")
            let openAIJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: openAIData) as? [String: Any])
            XCTAssertEqual(openAIJSON["object"] as? String, "chat.completion")
            let openAIChoice = try XCTUnwrap((openAIJSON["choices"] as? [[String: Any]])?.first)
            XCTAssertNotNil(openAIChoice["finish_reason"] as? String)
            XCTAssertNotNil((openAIJSON["usage"] as? [String: Any])?["prompt_tokens"])

            // One streaming Anthropic turn: the frames must end at message_stop
            // and the start frame must carry the prompt length.
            let anthropicBody = """
            {"model":"any","max_tokens":2,"stream":true,"messages":[{"role":"user","content":"The capital of France is"}]}
            """
            var anthropicRequest = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/messages")!)
            anthropicRequest.httpMethod = "POST"
            anthropicRequest.setValue("application/json", forHTTPHeaderField: "Content-Type")
            anthropicRequest.setValue("text/event-stream", forHTTPHeaderField: "Accept")
            anthropicRequest.httpBody = Data(anthropicBody.utf8)
            anthropicRequest.timeoutInterval = 900
            let (anthropicData, anthropicResponse) = try await URLSession.shared.data(for: anthropicRequest)
            let anthropicHTTP = try XCTUnwrap(anthropicResponse as? HTTPURLResponse)
            let transcript = String(decoding: anthropicData, as: UTF8.self)
            print("🔎 [inkling2 server] anthropic stream \(anthropicHTTP.statusCode): \(transcript.prefix(600))")
            XCTAssertEqual(anthropicHTTP.statusCode, 200)
            XCTAssertTrue(
                (anthropicHTTP.value(forHTTPHeaderField: "Content-Type") ?? "").contains("text/event-stream")
            )
            // A frame is a block ended by a blank line; the terminal marker is
            // the protocol's own, so it is asserted by NAME rather than by the
            // stream merely ending.
            let eventNames = transcript.components(separatedBy: "\n\n").compactMap { block -> String? in
                block.split(separator: "\n").first { $0.hasPrefix("event:") }.map {
                    String($0.dropFirst("event:".count)).trimmingCharacters(in: .whitespaces)
                }
            }
            print("🔎 [inkling2 server] anthropic events: \(eventNames)")
            XCTAssertTrue(eventNames.contains("message_start"), "no message_start frame")
            XCTAssertTrue(eventNames.contains("message_stop"), "the stream never reached message_stop")
            XCTAssertFalse(eventNames.contains("error"), "the stream carried an error frame")

            let rows = try await {
                let deadline = Date().addingTimeInterval(15)
                while Date() < deadline {
                    let rows = await store.fetch(limit: 50)
                    if rows.count >= 2 { return rows }
                    try await Task.sleep(nanoseconds: 50_000_000)
                }
                return await store.fetch(limit: 50)
            }()
            print("🔎 [inkling2 server] log rows: \(rows.map { "\($0.method) \($0.path) \($0.httpStatus) streaming=\($0.wasStreaming)" })")
            XCTAssertEqual(Set(rows.map(\.path)), ["/v1/chat/completions", "/v1/messages"])
        } catch {
            await ServerController.shared.stop()
            restore()
            throw error
        }
        await ServerController.shared.stop()
        restore()
        withExtendedLifetime(engine) {}
    }
    // MARK: The whole visit

    /// One complete visit on the device against the host's own `runVisit`, on
    /// the real checkpoint: every stage of a visit in its real order, through
    /// the loop's own schedule.
    ///
    /// Two host forwards over the same weights, because both sides mutate the
    /// visit's KV rows and convolution histories.
    func testTheDeviceVisitMatchesTheHostGraph() throws {
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        var shardBuffers: [UInt32: MTLBuffer] = [:]
        shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(config: config, catalog: catalog, shardBuffers: shardBuffers)
        let oracle = try Inkling2CPUForward(config: config, weights: source)
        let reference = try Inkling2CPUForward(config: config, weights: source)
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let metal = try Inkling2MetalForward(
            device: device, library: library, queue: queue, weights: deviceWeights, host: reference
        )
        let workspace = try Inkling2DeviceWorkspace(device: device, config: config)
        // The arenas a turn installs: without them the mixture's mmap binding is
        // refused by name on a device that cannot wire two bank segments at once.
        let arenaLine = try inkling2InstallExpertArenas(
            executor: metal, weights: deviceWeights, summary: summary, snapshot: snapshot,
            config: config, catalog: catalog, positions: 8
        )
        XCTAssertFalse(arenaLine.contains("no arena"), arenaLine)
        addTeardownBlock { metal.removeExpertArena() }

        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let ids = try tokenizer.encode(text: "Hi there")
        for (position, id) in ids.enumerated() {
            _ = try oracle.forwardToken(token: UInt32(id), position: position)
            _ = try reference.forwardToken(token: UInt32(id), position: position)
        }
        let position = ids.count
        // Layer 0 is a sliding layer, so the visit runs the shared-norm branch.
        let layer = 0
        let input = values(config.hiddenSize, seed: 71)
        // The stack the visit reads: the block read is over these plus the partial.
        var oracleStack = [values(config.hiddenSize, seed: 72)]
        var deviceStack = oracleStack

        let expected = try oracle.runVisit(
            layer: layer, pass: 0, hidden: input, blockStates: &oracleStack,
            messages: nil, position: position
        )
        let actual = try metal.runVisit(
            layer: layer, pass: 0, hidden: input, blockStates: &deviceStack,
            messages: nil, position: position, workspace: workspace
        )

        let scale = expected.output.reduce(Float(0)) { max($0, abs($1)) }
        let worst = zip(actual.output, expected.output).reduce(Float(0)) { max($0, abs($1.0 - $1.1)) }
        print("🔎 [inkling2 device] whole visit: \(worst / scale) relative")
        XCTAssertEqual(actual.attentionQueries, expected.attentionQueries)
        XCTAssertEqual(deviceStack.count, oracleStack.count)
        XCTAssertLessThanOrEqual(worst / scale, 3e-3, "the device visit against the host graph")
    }

    // MARK: INT8 KV parity on the device

    /// Phase 7's remaining item: the DEVICE graph with an INT8 KV cache against
    /// the same device graph with FP32, at the lengths the host gate uses.
    ///
    /// The parts are pinned separately -- the staging byte copy by
    /// `testAnInt8VisitStagesItsCompactRows`, the INT8 attention kernel against
    /// a CPU reference, and the FP32 device visit against the host graph -- so
    /// this case is about the WIRING they share: a sequence whose visit state
    /// holds bytes, whose host writes them, and whose every visit is served by
    /// the device attention at a length where a wrong scale stride, a stale row
    /// or a row read in the wrong form would move the logits.
    ///
    /// The two arms are walked ONE AFTER THE OTHER: the storage belongs to the
    /// host forward (it owns the visit state), so each arm needs its own
    /// executor, and a resident expert arena is ~1.9 GB beside the checkpoint's
    /// shard segments -- a concurrent pair would wire twice what the single-arm
    /// cases already do on a 16 GB machine.
    ///
    /// The bar is the host gate's shape: the greedy token agrees at every
    /// length, inside a measured mean/p99 envelope. Device arithmetic is
    /// deterministic as well, so the ceilings are a fidelity bar rather than a
    /// noise estimate, and the host's own INT8 envelope is recorded beside them
    /// in the support plan: the claim this case supports on its own is "the
    /// device cache is inside a band of this width", not "it meets the literal
    /// Phase 2 bound", which an 8-bit cache cannot meet on either side.
    ///
    /// Opt-in: it is two device walks over the real checkpoint.
    /// `touch /tmp/dynamoe_inkling2_device_int8` to run it.
    func testTheDeviceInt8CacheKeepsItsGreedyTokenAndStaysInsideItsBand() throws {
        guard FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_device_int8") else {
            throw XCTSkip(
                "opt-in: touch /tmp/dynamoe_inkling2_device_int8 (two device walks)"
            )
        }
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        var shardBuffers: [UInt32: MTLBuffer] = [:]
        shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )

        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let ids = try tokenizer.encode(
            text: "The quick brown fox jumps over the lazy dog, and the dog does not mind it at all."
        ).map { Int($0) }
        let lengths = [1, 2, 5, 9, 17]
        let longest = try XCTUnwrap(lengths.max())
        XCTAssertGreaterThanOrEqual(ids.count, longest)
        let positions = max(32, longest + 1)

        // One arm: a host forward built for `storage` -- it owns the visit
        // state, so it decides the form every visit holds -- its own executor,
        // a workspace laid out for the same form, and the arena a turn installs
        // (without it the mixture's mmap binding is refused by name).
        func walk(_ storage: Inkling2KVStorage) throws -> (logits: [[Float]], stagingBytes: Int) {
            let forward = try Inkling2CPUForward(
                config: config, weights: source,
                options: Inkling2ForwardOptions(maxPositions: positions, kvStorage: storage)
            )
            XCTAssertEqual(forward.sequence.storage, storage)
            XCTAssertEqual(forward.states.first?.storage, storage)
            let executor = try Inkling2MetalForward(
                device: device, library: library, queue: queue,
                weights: deviceWeights, host: forward
            )
            let workspace = try Inkling2DeviceWorkspace(
                device: device, config: config,
                stagedPositions: positions, storage: storage
            )
            XCTAssertEqual(workspace.stagedStorage, storage)
            defer {
                forward.visitRunner = nil
                forward.headRunner = nil
                executor.removeExpertArena()
            }
            let arenaLine = try inkling2InstallExpertArenas(
                executor: executor, weights: deviceWeights, summary: summary,
                snapshot: snapshot, config: config, catalog: catalog,
                positions: positions, kvElementBytes: storage.bytesPerElement
            )
            XCTAssertFalse(arenaLine.contains("no arena"), arenaLine)
            forward.visitRunner = { layer, pass, hidden, blockStates, messages, position in
                try executor.runVisit(
                    layer: layer, pass: pass, hidden: hidden, blockStates: &blockStates,
                    messages: messages, position: position, workspace: workspace
                )
            }
            forward.headRunner = { hidden in
                try executor.headLogits(hidden: hidden, workspace: workspace)
            }
            var logits: [[Float]] = []
            logits.reserveCapacity(longest)
            for (position, id) in ids.prefix(longest).enumerated() {
                logits.append(try forward.forwardToken(token: UInt32(id), position: position))
            }
            return (logits, workspace.stagedKeys.length + workspace.stagedValues.length)
        }

        let exact = try walk(.float32)
        let compact = try walk(.int8)
        XCTAssertEqual(
            compact.stagingBytes * 4, exact.stagingBytes,
            "the INT8 staging buffers must be a quarter of the FP32 ones"
        )
        // The arms are interleaved: the elementwise difference is meaningless if
        // a stray arena or workspace survived the first walk.
        XCTAssertEqual(exact.logits.count, longest)
        XCTAssertEqual(compact.logits.count, longest)
        print(
            "\u{1F50E} [inkling2 device int8] staging "
                + "\(exact.stagingBytes) B FP32 vs \(compact.stagingBytes) B INT8"
        )

        func ranked(_ logits: [Float], count: Int) -> [(id: Int, value: Float)] {
            logits.enumerated()
                .sorted { $0.element > $1.element }
                .prefix(count)
                .map { (id: $0.offset, value: $0.element) }
        }

        for length in lengths {
            let exactRow = exact.logits[length - 1]
            let compactRow = compact.logits[length - 1]
            XCTAssertEqual(exactRow.count, compactRow.count, "length \(length)")
            var violations = 0
            var worstAbsolute: Float = 0
            var worstIndex = 0
            var worstRatio: Float = 0
            var differences: [Float] = []
            differences.reserveCapacity(exactRow.count)
            for index in 0..<exactRow.count {
                let reference = exactRow[index]
                let allowed = 5e-4 + 5e-4 * abs(reference)
                let difference = abs(compactRow[index] - reference)
                if difference > allowed { violations += 1 }
                differences.append(difference)
                if difference > worstAbsolute { worstAbsolute = difference; worstIndex = index }
                worstRatio = max(worstRatio, difference / (1 + abs(reference)))
            }
            let mean = differences.reduce(0, +) / Float(differences.count)
            let p99 = differences.sorted()[Int(0.99 * Float(differences.count - 1))]
            let exactTop = ranked(exactRow, count: 2)
            let compactTop = ranked(compactRow, count: 2)
            let margin = exactTop[0].value - exactTop[1].value
            print(
                "\u{1F50E} [inkling2 device int8] length \(length): \(violations) of "
                    + "\(exactRow.count) logits past the Phase 2 bound; worst "
                    + String(format: "%.3g", worstAbsolute)
                    + " at id \(worstIndex) (|ref| "
                    + String(format: "%.3g", abs(exactRow[worstIndex])) + "), mean "
                    + String(format: "%.3g", mean)
                    + ", p99 " + String(format: "%.3g", p99)
                    + ", max diff/(1+|ref|) " + String(format: "%.3g", worstRatio)
                    + ", greedy "
                    + (exactTop[0].id == compactTop[0].id ? "agrees" : "DIFFERS")
                    + " (\(exactTop[0].id) vs \(compactTop[0].id)), FP32 margin "
                    + String(format: "%.4g", margin)
            )
            XCTAssertEqual(
                compactTop[0].id, exactTop[0].id,
                "length \(length): the device INT8 cache argues for a different token, at a "
                    + String(format: "%.4g", margin) + " FP32 margin"
            )
            // The measured envelope, with roughly 2x headroom over the run that
            // set it. The device arm quantizes on the host and reads bytes in
            // the kernel, so a dropped scale, a row-wide scale, a wrong KV-head
            // split or a row staged in the other form each move the mean by far
            // more than the headroom.
            //
            // `hostMean` is the same comparison measured on the HOST graph in
            // `testTheInt8CacheKeepsItsGreedyTokenAndStaysInsideItsBand`. The
            // device is held to 1.5x it, which is the claim this case can make
            // about the kernel rather than the quantizer: quantization error is
            // the host's, so a device arm that is materially noisier than the
            // host's has a device defect, not a cache form.
            let ceilings: (mean: Float, p99: Float, hostMean: Float) = switch length {
            case 1: (0.016, 0.051, 0.0076)
            case 2: (0.032, 0.101, 0.0155)
            case 5: (0.06, 0.192, 0.031)
            case 9: (0.12, 0.38, 0.059)
            default: (0.28, 0.88, 0.139)
            }
            XCTAssertLessThan(mean, ceilings.mean, "length \(length) mean absolute difference")
            XCTAssertLessThan(p99, ceilings.p99, "length \(length) p99 absolute difference")
            XCTAssertLessThan(
                mean, 1.5 * ceilings.hostMean,
                "length \(length): the device arm is materially noisier than the host's own INT8 arm"
            )
        }
        print(
            "\u{1F50E} [inkling2 device int8] the bar is greedy agreement plus the measured "
                + "mean/p99 envelope; the literal Phase 2 bound is unmeetable by an 8-bit cache"
        )
    }

    // MARK: Past the window

    /// Phase 7 item 4's first named gate: the 1,024-ring ROLLOVER, in a real
    /// device walk that crosses it.
    ///
    /// Nothing in this family had ever run past 17 positions, so the ring had
    /// never dropped a row under the device attention and the full visits had
    /// never staged more than a handful. Slice 27 priced the copy; this runs
    /// it. The walk is `window + 8` positions, so every windowed visit drops
    /// exactly eight rows and every full visit holds all of them.
    ///
    /// What is asserted, in the order a rollover bug would show up:
    ///   * the ring holds exactly `window` rows and its `windowStart` advanced
    ///     by the number of dropped rows -- a ring that never dropped would
    ///     hold `positions`, and one that dropped from the wrong end would
    ///     change `windowStart` without changing the count;
    ///   * the full visits hold every position, so a ring that silently
    ///     truncated them is caught by the same check in the other direction;
    ///   * the staging copy at the boundary is exactly the ring's rows (the
    ///     constant term slice 27 measured) and exactly every row for a full
    ///     visit (the linear term);
    ///   * the sequence stays CONSISTENT and its token history is complete,
    ///     which is what makes a prefix past the rollover resumable at all;
    ///   * every logit is finite, and the FP32 and INT8 arms argue for the
    ///     same greedy token at all four sampled positions (1,024, 1,025,
    ///     1,028, 1,032), with the elementwise width printed rather than
    ///     asserted: it is position-dependent past the window, no envelope has
    ///     been measured at this length, and inventing one would be a claim.
    ///
    /// Opt-in: two device walks of 1,032 positions.
    /// `touch /tmp/dynamoe_inkling2_rollover` to run it.
    func testAWalkPastTheWindowRollsTheRingAndKeepsEveryRowInOrder() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_rollover"),
            "opt-in: touch /tmp/dynamoe_inkling2_rollover (two device walks past the window)"
        )
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let seed = try tokenizer.encode(
            text: "The quick brown fox jumps over the lazy dog, and the dog does not mind it at all."
        ).map { Int($0) }
        XCTAssertFalse(seed.isEmpty)

        let window = config.slidingWindowSize
        XCTAssertEqual(window, 1_024)
        let positions = window + 8
        // A deterministic 1,032-token prompt out of repeated seed text.
        let ids = (0..<positions).map { seed[$0 % seed.count] }

        /// One arm: a host forward built for `storage` (it owns the visit
        /// state, so it decides the form), its own executor, a workspace laid
        /// out for the same form and the whole walk, and the arena a turn
        /// installs. Returns the logits at the boundary and at the end, plus
        /// the ring's shape and the staging counts at the boundary.
        func walk(_ storage: Inkling2KVStorage) throws -> (
            samples: [(position: Int, logits: [Float])], ringRows: Int, ringStart: Int,
            fullRows: Int, windowedStaged: Int, fullStaged: Int, seconds: Double
        ) {
            let forward = try Inkling2CPUForward(
                config: config, weights: source,
                options: Inkling2ForwardOptions(maxPositions: positions, kvStorage: storage)
            )
            let executor = try Inkling2MetalForward(
                device: device, library: library, queue: queue,
                weights: deviceWeights, host: forward
            )
            let workspace = try Inkling2DeviceWorkspace(
                device: device, config: config, stagedPositions: positions, storage: storage
            )
            defer {
                forward.visitRunner = nil
                forward.headRunner = nil
                executor.removeExpertArena()
            }
            let arenaLine = try inkling2InstallExpertArenas(
                executor: executor, weights: deviceWeights, summary: summary,
                snapshot: snapshot, config: config, catalog: catalog,
                positions: positions, kvElementBytes: storage.bytesPerElement
            )
            XCTAssertFalse(arenaLine.contains("no arena"), arenaLine)
            forward.visitRunner = { layer, pass, hidden, blockStates, messages, position in
                try executor.runVisit(
                    layer: layer, pass: pass, hidden: hidden, blockStates: &blockStates,
                    messages: messages, position: position, workspace: workspace
                )
            }
            forward.headRunner = { hidden in
                try executor.headLogits(hidden: hidden, workspace: workspace)
            }

            // Four positions, so the elementwise width can be read as a trend
            // rather than from one pair: the last one before the ring is full,
            // the first one that dropped a row, and two more past it.
            let sampled = [window - 1, window, window + 3, positions - 1]
            var samples: [(position: Int, logits: [Float])] = []
            // The walk's own wall, so the attention's share can be compared
            // across a change to the attention path without a second instrument.
            let began = DispatchTime.now().uptimeNanoseconds
            for (position, id) in ids.enumerated() {
                let logits = try forward.forwardToken(token: UInt32(id), position: position)
                if sampled.contains(position) { samples.append((position, logits)) }
            }
            let seconds = Double(DispatchTime.now().uptimeNanoseconds - began) / 1e9
            XCTAssertEqual(samples.count, sampled.count)
            XCTAssertFalse(samples.first?.logits.isEmpty ?? true)

            // The sequence's own account of the walk.
            XCTAssertEqual(forward.sequence.committedPositions, positions)
            XCTAssertTrue(
                forward.sequence.isConsistent,
                "every visit must have committed the same positions and the history must match"
            )
            XCTAssertEqual(forward.sequence.tokenHistory, ids)
            // A resume past the rollover is evidence-backed: every position but
            // the last matches, which is the most a caller may reuse.
            XCTAssertEqual(
                forward.sequence.reusablePrefix(proposedPrefix: positions, promptTokenIds: ids),
                positions - 1
            )

            // The ring's shape, per visit kind.
            let windowedVisits = forward.sequence.visits.filter { !$0.isFullAttention }
            let fullVisits = forward.sequence.visits.filter { $0.isFullAttention }
            XCTAssertEqual(windowedVisits.count, 40)
            XCTAssertEqual(fullVisits.count, 8)
            for visit in windowedVisits {
                XCTAssertEqual(visit.rowCount, window, "a ring must hold exactly its window")
                XCTAssertEqual(visit.windowStart, positions - window, "the ring must have dropped 8 rows")
                XCTAssertEqual(visit.committedPositions, positions)
            }
            for visit in fullVisits {
                XCTAssertEqual(visit.rowCount, positions, "a full visit must hold every position")
                XCTAssertEqual(visit.windowStart, 0)
                XCTAssertEqual(visit.committedPositions, positions)
            }

            // The staging copy at the boundary: constant for a ring, linear for
            // a full visit (slice 27's two terms, measured in place).
            let windowed = try XCTUnwrap(windowedVisits.first)
            let full = try XCTUnwrap(fullVisits.first)
            let windowedStaged = try workspace.stage(windowed)
            let fullStaged = try workspace.stage(full)
            XCTAssertEqual(windowedStaged, window)
            XCTAssertEqual(fullStaged, positions)
            return (
                samples,
                windowed.rowCount, windowed.windowStart,
                full.rowCount, windowedStaged, fullStaged, seconds
            )
        }

        let exact = try walk(.float32)
        let compact = try walk(.int8)
        XCTAssertEqual(exact.ringRows, compact.ringRows)
        XCTAssertEqual(exact.ringStart, compact.ringStart)
        XCTAssertEqual(exact.windowedStaged, compact.windowedStaged)
        XCTAssertEqual(exact.fullStaged, compact.fullStaged)
        print(
            "\u{1F50E} [inkling2 rollover] past \(window): a ring holds \(exact.ringRows) rows from "
                + "\(exact.ringStart), a full visit holds \(exact.fullRows); the staging copy is "
                + "\(exact.windowedStaged) rows for the ring and \(exact.fullStaged) for the full visit"
        )
        print(String(
            format: "\u{1F50E} [inkling2 rollover] %d positions: FP32 %.1f s (%.1f ms/position), "
                + "INT8 %.1f s (%.1f ms/position)",
            positions, exact.seconds, exact.seconds * 1_000 / Double(positions),
            compact.seconds, compact.seconds * 1_000 / Double(positions)
        ))

        func compare(_ label: String, _ exactRow: [Float], _ compactRow: [Float]) {
            XCTAssertEqual(exactRow.count, compactRow.count)
            var worst: Float = 0
            var differences: [Float] = []
            differences.reserveCapacity(exactRow.count)
            var exactTop = (id: -1, value: -Float.infinity)
            var compactTop = (id: -1, value: -Float.infinity)
            var nonFinite = 0
            for index in 0..<exactRow.count {
                let reference = exactRow[index]
                let other = compactRow[index]
                if !reference.isFinite || !other.isFinite { nonFinite += 1 }
                let difference = abs(other - reference)
                worst = max(worst, difference)
                differences.append(difference)
                if reference > exactTop.value { exactTop = (index, reference) }
                if other > compactTop.value { compactTop = (index, other) }
            }
            XCTAssertEqual(nonFinite, 0, "\(label): every logit must be finite")
            let mean = differences.reduce(0, +) / Float(max(1, differences.count))
            let p99 = differences.sorted()[Int(0.99 * Float(max(0, differences.count - 1)))]
            print(
                "\u{1F50E} [inkling2 rollover] \(label): worst " + String(format: "%.4g", worst)
                    + ", mean " + String(format: "%.4g", mean)
                    + ", p99 " + String(format: "%.4g", p99)
                    + ", greedy " + (exactTop.id == compactTop.id ? "agrees" : "DIFFERS")
                    + " (\(exactTop.id) vs \(compactTop.id)), FP32 margin "
                    + String(format: "%.4g", exactTop.value - (exactRow.sorted().dropLast().last ?? 0))
            )
            // Greedy agreement is the bar at this length: no envelope has been
            // measured past the window, and an invented one would be a claim.
            XCTAssertEqual(
                compactTop.id, exactTop.id,
                "\(label): the INT8 cache argues for a different token past the window"
            )
        }
        XCTAssertEqual(exact.samples.count, compact.samples.count)
        for (left, right) in zip(exact.samples, compact.samples) {
            XCTAssertEqual(left.position, right.position)
            compare("at \(left.position + 1) positions", left.logits, right.logits)
        }
        print(
            "\u{1F50E} [inkling2 rollover] the ring and the deep cache both run past "
                + "\(window) positions; the elementwise width is printed, not asserted"
        )
    }

    // MARK: Where the INT8 width comes from

    /// Slice 28 recorded a step in the INT8-versus-FP32 logit width between
    /// 1,025 and 1,028 positions and refused to fit a ceiling to four points.
    /// This walks the same prompt once more and reads EVERY position across
    /// the boundary (1,012 through 1,032, so the regime before the ring is
    /// full is in the same table), and puts the three quantities that could
    /// move together side by side:
    ///
    ///   * the width, absolutely and relative to the FP32 row's own standard
    ///     deviation, range and top-1-over-top-2 margin -- a CONSTANT relative
    ///     width means the cache's error is a fixed fraction of whatever the
    ///     row is doing, which is exactly what a per-token scale implies;
    ///   * the FP32 row's own sharpness (std, range, margin), which moves if
    ///     the model's distribution sharpens;
    ///   * the KV rows' magnitude (per-head max abs over the newest row of
    ///     every visit, split by kind), which is the quantity that SETS the
    ///     INT8 step: `scale = max(abs(x)) / 127` per token per head.
    ///
    /// The distinction this is built to settle: if the absolute width steps
    /// while `/std`, `/range` and `/margin` stay flat and the KV magnitude
    /// steps, the cache is faithful and the model's state simply got bigger
    /// -- a measurement of the model, not a cache bug. If a relative column
    /// steps too, the cache itself changed behaviour at that position.
    ///
    /// Asserted: every logit finite, the ring's shape at the boundary, and
    /// greedy agreement at every sampled position. The table is printed and
    /// no ceiling is asserted, because the open question is what the width is
    /// a function of.
    ///
    /// Opt-in: two device walks of 1,032 positions (~25 min).
    /// `touch /tmp/dynamoe_inkling2_widthstep` to run it.
    func testWhichPositionTheInt8WidthStepsAtAndWhatMovesWithIt() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_widthstep"),
            "opt-in: touch /tmp/dynamoe_inkling2_widthstep (two device walks, ~25 min)"
        )
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let seed = try tokenizer.encode(
            text: "The quick brown fox jumps over the lazy dog, and the dog does not mind it at all."
        ).map { Int($0) }
        XCTAssertFalse(seed.isEmpty)

        let window = config.slidingWindowSize
        XCTAssertEqual(window, 1_024)
        let positions = window + 8
        // The same prompt slice 28 walked, so the two tables are comparable.
        let ids = (0..<positions).map { seed[$0 % seed.count] }

        /// Twenty positions: eight before the ring is full, the last one that
        /// is not, and every position past the rollover. A step is only a step
        /// if the positions on either side of it are on a line.
        let sampled = Array((window - 12)..<positions)
        XCTAssertEqual(sampled.count, 20)
        XCTAssertEqual(sampled.first, 1_012)
        XCTAssertEqual(sampled.last, 1_031)
        let isSampled = Set(sampled)

        /// Per-head max abs of a visit's newest row. In FP32 storage that is
        /// the row itself; in INT8 it is reconstructed from the stored scale
        /// (`round(FP16(maxAbs)) * 127`), so the two arms report the SAME
        /// quantity and the number is also the step size the quantizer used.
        func headMaxima(_ visit: Inkling2VisitState) -> [Float] {
            let row = visit.rowCount - 1
            guard row >= 0 else { return [] }
            if let quantized = visit.quantizedKey(row) {
                return quantized.scales.map { Float(Float16(bitPattern: $0)) * 127 }
            }
            guard let keys = visit.keys.last else { return [] }
            let width = visit.headWidth
            var maxima: [Float] = []
            maxima.reserveCapacity(visit.heads)
            for head in 0..<visit.heads {
                let range = (head * width)..<min(keys.count, (head + 1) * width)
                maxima.append(range.reduce(0) { Swift.max($0, abs(keys[$1])) })
            }
            return maxima
        }

        func magnitudes(_ visits: [Inkling2VisitState]) -> (mean: Float, worst: Float) {
            var sum: Float = 0
            var count = 0
            var worst: Float = 0
            for visit in visits {
                for value in headMaxima(visit) {
                    sum += value
                    count += 1
                    worst = Swift.max(worst, value)
                }
            }
            return (count > 0 ? sum / Float(count) : 0, worst)
        }

        struct Sample {
            let position: Int
            let logits: [Float]
            let ringRows: Int
            let ringStart: Int
            let fullRows: Int
            let windowedMagnitude: (mean: Float, worst: Float)
            let fullMagnitude: (mean: Float, worst: Float)
        }

        func walk(_ storage: Inkling2KVStorage) throws -> [Sample] {
            let forward = try Inkling2CPUForward(
                config: config, weights: source,
                options: Inkling2ForwardOptions(maxPositions: positions, kvStorage: storage)
            )
            let executor = try Inkling2MetalForward(
                device: device, library: library, queue: queue,
                weights: deviceWeights, host: forward
            )
            let workspace = try Inkling2DeviceWorkspace(
                device: device, config: config, stagedPositions: positions, storage: storage
            )
            defer {
                forward.visitRunner = nil
                forward.headRunner = nil
                executor.removeExpertArena()
            }
            let arenaLine = try inkling2InstallExpertArenas(
                executor: executor, weights: deviceWeights, summary: summary,
                snapshot: snapshot, config: config, catalog: catalog,
                positions: positions, kvElementBytes: storage.bytesPerElement
            )
            XCTAssertFalse(arenaLine.contains("no arena"), arenaLine)
            forward.visitRunner = { layer, pass, hidden, blockStates, messages, position in
                try executor.runVisit(
                    layer: layer, pass: pass, hidden: hidden, blockStates: &blockStates,
                    messages: messages, position: position, workspace: workspace
                )
            }
            forward.headRunner = { hidden in
                try executor.headLogits(hidden: hidden, workspace: workspace)
            }

            var samples: [Sample] = []
            for (position, id) in ids.enumerated() {
                let logits = try forward.forwardToken(token: UInt32(id), position: position)
                guard isSampled.contains(position) else { continue }
                let visits = forward.sequence.visits
                let ring = visits.first { !$0.isFullAttention }
                let full = visits.first { $0.isFullAttention }
                samples.append(
                    Sample(
                        position: position, logits: logits,
                        ringRows: ring?.rowCount ?? -1, ringStart: ring?.windowStart ?? -1,
                        fullRows: full?.rowCount ?? -1,
                        windowedMagnitude: magnitudes(visits.filter { !$0.isFullAttention }),
                        fullMagnitude: magnitudes(visits.filter { $0.isFullAttention })
                    )
                )
            }
            XCTAssertEqual(samples.count, sampled.count)
            XCTAssertEqual(forward.sequence.committedPositions, positions)
            XCTAssertTrue(forward.sequence.isConsistent)
            // The ring's shape, so a table row is never read from a visit that
            // silently stopped dropping: before the boundary it is filling, at
            // and past it every windowed visit holds exactly the window.
            for sample in samples {
                let expected = Swift.min(sample.position + 1, window)
                XCTAssertEqual(sample.ringRows, expected, "position \(sample.position + 1): ring rows")
                XCTAssertEqual(sample.ringStart, Swift.max(0, sample.position + 1 - window))
                XCTAssertEqual(sample.fullRows, sample.position + 1)
            }
            return samples
        }

        struct Shape {
            let std: Float
            let range: Float
            let margin: Float
            let top: Int
        }

        func shape(_ row: [Float]) -> Shape {
            var sum: Float = 0
            var squares: Float = 0
            var lowest = Float.infinity
            var highest = -Float.infinity
            var top = (id: -1, value: -Float.infinity)
            var second = -Float.infinity
            for (index, value) in row.enumerated() {
                sum += value
                squares += value * value
                lowest = Swift.min(lowest, value)
                highest = Swift.max(highest, value)
                if value > top.value {
                    second = top.value
                    top = (index, value)
                } else if value > second {
                    second = value
                }
            }
            let count = Float(Swift.max(1, row.count))
            let mean = sum / count
            let variance = Swift.max(0, squares / count - mean * mean)
            return Shape(
                std: variance.squareRoot(), range: highest - lowest,
                margin: top.value - second, top: top.id
            )
        }

        func formatted(_ value: Float) -> String { String(format: "%.4g", value) }

        let exact = try walk(.float32)
        let compact = try walk(.int8)
        XCTAssertEqual(exact.count, compact.count)

        print(
            "\u{1F50E} [inkling2 width] columns: absolute width (mean/worst), the same mean "
                + "divided by the FP32 row's std / range / decision margin, then the FP32 "
                + "row's own std, range and margin, then the newest KV row's per-head max abs "
                + "(which sets the INT8 step) for a windowed and a full visit"
        )
        var flips: [Int] = []
        for (reference, other) in zip(exact, compact) {
            XCTAssertEqual(reference.position, other.position)
            XCTAssertEqual(other.ringStart, reference.ringStart)
            XCTAssertEqual(other.ringRows, reference.ringRows)
            let left = shape(reference.logits)
            let right = shape(other.logits)
            var worst: Float = 0
            var differences: [Float] = []
            differences.reserveCapacity(reference.logits.count)
            var nonFinite = 0
            for index in 0..<reference.logits.count {
                let a = reference.logits[index]
                let b = other.logits[index]
                if !a.isFinite || !b.isFinite { nonFinite += 1 }
                let difference = abs(b - a)
                worst = Swift.max(worst, difference)
                differences.append(difference)
            }
            XCTAssertEqual(nonFinite, 0, "position \(reference.position + 1): every logit must be finite")
            let mean = differences.reduce(0, +) / Float(Swift.max(1, differences.count))
            let agrees = left.top == right.top
            if !agrees { flips.append(reference.position + 1) }
            print(
                "\u{1F50E} [inkling2 width] \(reference.position + 1) pos"
                    + " | width " + formatted(mean) + "/" + formatted(worst)
                    + " | /std " + formatted(mean / Swift.max(left.std, 1e-6))
                    + " /range " + formatted(mean / Swift.max(left.range, 1e-6))
                    + " /margin " + formatted(mean / Swift.max(left.margin, 1e-6))
                    + " | fp32 std " + formatted(left.std) + " range " + formatted(left.range)
                    + " margin " + formatted(left.margin)
                    + " | kv win " + formatted(reference.windowedMagnitude.mean)
                    + "/" + formatted(reference.windowedMagnitude.worst)
                    + " full " + formatted(reference.fullMagnitude.mean)
                    + "/" + formatted(reference.fullMagnitude.worst)
                    + " | ring " + String(reference.ringRows) + "@" + String(reference.ringStart)
                    + " | " + (agrees ? "agrees" : "FLIPS")
            )
        }
        XCTAssertTrue(
            flips.isEmpty,
            "the INT8 cache changes the greedy token at positions \(flips)"
        )
    }

    // MARK: The two BF16 projection forms

    /// `bf16_gemv` and `bf16_gemv_rows` must compute the same dot product.
    ///
    /// They are one piece of arithmetic with the reduction in a different place:
    /// one thread walks a whole output row, or 128 lanes walk it and `simd_sum`.
    /// Slice 42 turned the choice into a rule (`Inkling2MetalForward.gemvForm`),
    /// so the two must agree to float rounding or the rule is choosing between
    /// two different models. The reference is the host's own double-precision
    /// dot product, not the other GPU form: two forms agreeing with each other
    /// while both truncate the same column is the failure this shape of test is
    /// for.
    ///
    /// `encodeProjection` is the production binding, called here rather than
    /// re-implemented. A test with its own copy of the bindings would let the two
    /// drift, and the binding is what is under test.
    ///
    /// The shapes are the published beds AND two deliberately awkward ones: an
    /// odd row count and a column count that is not a multiple of four, so the
    /// remainder loop and the last threadgroup's bounds run rather than being
    /// assumed.
    func testTheTwoProjectionFormsComputeTheSameDotProduct() throws {
        let (device, library, queue) = try environment()
        var pipelines: [Inkling2MetalForward.GemvForm: MTLComputePipelineState] = [:]
        for form in Inkling2MetalForward.GemvForm.allCases {
            let function = try XCTUnwrap(
                library.makeFunction(name: form.kernelName),
                "the shader library has no kernel '\(form.kernelName)'"
            )
            pipelines[form] = try device.makeComputePipelineState(function: function)
        }
        // (rows, columns, positions): the three published projection beds, the
        // (rows, columns, positions): the three published projection beds, the
        // router's narrow bed, and three ragged shapes -- two at one position and
        // one at a full block of eight, because `bf16_gemv_rows8`'s remainder loop
        // reads every position's row and a wrong row stride is invisible at one.
        let shapes: [(rows: Int, columns: Int, positions: Int)] = [
            (3_072, 2_304, 1), (1_024, 2_304, 1), (2_304, 3_072, 1), (128, 2_304, 1),
            (129, 258, 1), (17, 30, 1), (129, 258, 8)
        ]
        for shape in shapes {
            let (rows, columns, positions) = shape
            // A weight with both signs and a wide exponent spread, truncated to
            // BF16 the way the kernel reads it back. ONE matrix: the positions
            // share it and vary only their input row, which is what the walk and
            // the block path both bind.
            var weightBits = [UInt16](repeating: 0, count: rows * columns)
            for index in 0..<weightBits.count {
                let mixed = (index &* 37 &+ 11) % 61
                let sign: Float = index % 7 == 0 ? -1 : 1
                let value = sign * (Float(mixed) + 0.5) / 32
                weightBits[index] = UInt16(truncatingIfNeeded: value.bitPattern >> 16)
            }
            var input = [Float](repeating: 0, count: columns * positions)
            for index in 0..<input.count {
                let mixed = (index &* 23 &+ 5) % 47
                input[index] = (Float(mixed) + 0.25) / 16 * (index % 5 == 0 ? -1 : 1)
            }
            let weightBuffer = try XCTUnwrap(
                weightBits.withUnsafeBytes { bytes in
                    device.makeBuffer(
                        bytes: bytes.baseAddress!, length: bytes.count, options: .storageModeShared
                    )
                }
            )
            let inputBuffer = try XCTUnwrap(
                input.withUnsafeBytes { bytes in
                    device.makeBuffer(
                        bytes: bytes.baseAddress!, length: bytes.count, options: .storageModeShared
                    )
                }
            )
            // The host's own double-precision dot product.
            var reference = [Double](repeating: 0, count: rows * positions)
            for token in 0..<positions {
                for row in 0..<rows {
                    var total = 0.0
                    for column in 0..<columns {
                        let bits = UInt32(weightBits[row * columns + column]) << 16
                        total += Double(Float(bitPattern: bits)) * Double(input[token * columns + column])
                    }
                    reference[token * rows + row] = total
                }
            }
            for form in Inkling2MetalForward.GemvForm.allCases {
                let outputBuffer = try XCTUnwrap(
                    device.makeBuffer(
                        length: rows * positions * MemoryLayout<Float>.stride,
                        options: .storageModeShared
                    )
                )
                let arena = Inkling2ScalarArena(device: device)
                defer { arena.clear() }
                let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                Inkling2MetalForward.encodeProjection(
                    encoder, pipeline: try XCTUnwrap(pipelines[form]),
                    weight: weightBuffer, weightOffset: 0,
                    input: inputBuffer, inputOffset: 0,
                    output: outputBuffer, outputOffset: 0,
                    rows: rows, columns: columns, positions: positions,
                    form: form, arena: arena
                )
                encoder.endEncoding()
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                if let error = commandBuffer.error { throw error }
                let actual = outputBuffer.contents().bindMemory(
                    to: Float.self, capacity: rows * positions
                )
                var worst = 0.0
                for index in 0..<(rows * positions) {
                    let expected = reference[index]
                    let scale = max(abs(expected), 1e-6)
                    worst = max(worst, abs(Double(actual[index]) - expected) / scale)
                }
                print(
                    "\u{1F50E} [inkling2 gemv] \(form.rawValue) \(rows)x\(columns)x\(positions): "
                        + String(format: "worst %.2e relative", worst)
                )
                // 1e-5: 3,072 products of order 10 summed in float accumulate a
                // few 1e-7 relative, and the two forms reorder them.
                XCTAssertLessThanOrEqual(
                    worst, 1e-5, "\(form.rawValue) at \(rows)x\(columns)x\(positions)"
                )
            }
        }
    }

    // MARK: The scalar argument path

    /// What a dispatch's `constant` arguments cost to bind, with and without a
    /// whole `MTLBuffer` per argument.
    ///
    /// Every scalar the mixture's kernels take was bound through
    /// `Inkling2ScalarArena.make`, i.e. as a `MTLBuffer` created to carry four or
    /// eight bytes and dropped once the command buffer retired. A routed expert
    /// binds 23 of them (nine for each projection, three for the SwiGLU, two for
    /// the fold) and a visit routes eight, so the mixture encodes 184
    /// allocations before it commits anything -- against slice 42's measurement
    /// of 0.22 ms for that encode, the second-largest single number in a
    /// position.
    ///
    /// This prices the mechanism on its own, with no checkpoint and no kernel
    /// arithmetic to hide behind: the same 184 scalar binds, one way and then the
    /// other, onto a live encoder. The arms are interleaved inside each round and
    /// round one is discarded, because a first-timed arm reads slow for being
    /// first and that artefact has already been recorded twice in this loop.
    ///
    /// Opt-in: `touch /tmp/dynamoe_inkling2_bind_cost`.
    func testWhatABufferPerScalarArgumentCostsToEncode() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_bind_cost"),
            "opt-in: touch /tmp/dynamoe_inkling2_bind_cost"
        )
        let (device, library, queue) = try environment()
        let function = try XCTUnwrap(
            library.makeFunction(name: "inkling_weighted_accumulate_f32")
        )
        let pipeline = try device.makeComputePipelineState(function: function)
        let width = 2_304
        let accumulator = try XCTUnwrap(
            device.makeBuffer(length: width * 4, options: .storageModeShared)
        )
        let source = try XCTUnwrap(
            device.makeBuffer(length: width * 4, options: .storageModeShared)
        )
        // 23 binds a routed expert's four dispatches, eight experts a visit.
        let binds = 8 * 23

        enum Arm: String, CaseIterable {
            case bufferPerScalar
            case inlineBytes
        }

        /// One real dispatch behind the binds, encoded and waited on: an encoder
        /// whose command buffer never runs is not the path the walk pays for, and
        /// the buffers have to stay alive until it has.
        func encode(_ arm: Arm) throws -> (encode: Double, drain: Double) {
            let arena = Inkling2ScalarArena(device: device)
            defer { arena.clear() }
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            var weight: Float = 1
            let began = DispatchTime.now().uptimeNanoseconds
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(accumulator, offset: 0, index: 0)
            encoder.setBuffer(source, offset: 0, index: 1)
            encoder.setBytes(&weight, length: MemoryLayout<Float>.stride, index: 2)
            switch arm {
            case .bufferPerScalar:
                for _ in 0..<binds {
                    encoder.setBuffer(arena.make(UInt32(width)), offset: 0, index: 3)
                }
            case .inlineBytes:
                for _ in 0..<binds {
                    var count = UInt32(width)
                    encoder.setBytes(&count, length: MemoryLayout<UInt32>.stride, index: 3)
                }
            }
            encoder.endEncoding()
            let encoded = DispatchTime.now().uptimeNanoseconds
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            let drained = DispatchTime.now().uptimeNanoseconds
            return (
                Double(encoded - began) / 1e6,
                Double(drained - encoded) / 1e6
            )
        }

        let rounds = 5
        var samples: [Arm: [(encode: Double, drain: Double)]] = [:]
        for round in 0..<rounds {
            for arm in (round % 2 == 0 ? Arm.allCases : Arm.allCases.reversed()) {
                samples[arm, default: []].append(try encode(arm))
            }
        }
        for arm in Arm.allCases {
            let measured = Array(samples[arm]!.dropFirst())
            let encode = measured.map(\.encode).reduce(0, +) / Double(measured.count)
            let drain = measured.map(\.drain).reduce(0, +) / Double(measured.count)
            print(
                "\u{1F50E} [inkling2 bind] \(arm.rawValue): encode "
                    + String(format: "%.4f ms", encode)
                    + String(format: " for %d binds = %.3f us each", binds,
                             encode * 1_000 / Double(binds))
                    + String(format: ", drain %.4f ms", drain)
            )
        }
        let perBuffer = Array(samples[.bufferPerScalar]!.dropFirst())
            .map(\.encode).reduce(0, +) / Double(rounds - 1)
        let inline = Array(samples[.inlineBytes]!.dropFirst())
            .map(\.encode).reduce(0, +) / Double(rounds - 1)
        print(
            "\u{1F50E} [inkling2 bind] a mixture's encode: "
                + String(format: "%.4f -> %.4f ms per visit (%.2fx)", perBuffer, inline,
                         inline > 0 ? perBuffer / inline : 0)
        )
        // The direction is the assertion and the ratio is the result: if the
        // allocation were never the cost, the inline arm would not be the faster
        // one and this fails. The size of the win is printed, and is measured
        // in place by the walk's `/tmp/dynamoe_inkling2_bind_form` arm.
        XCTAssertLessThan(
            inline, perBuffer,
            "binding a scalar inline must be cheaper than allocating a buffer for it"
        )
    }

    // MARK: Where a past-the-window position spends its time

    /// `testAWalkPastTheWindowRollsTheRingAndKeepsEveryRowInOrder` measures the
    /// position's TOTAL, and slice 32's split attention cut the long-row
    /// attention kernel 13.5x at this row count while that total did not move
    /// (754 ms per position against the recorded 720). A kernel six times
    /// faster whose effect is invisible says the position is not paid at the
    /// attention kernel -- so this case splits the position instead of arguing
    /// about it.
    ///
    /// Two measurements at the same walk, no checkpoint math beyond loading the
    /// graphs: the executor's own stage profile over the last 24 positions, and
    /// one windowed visit's attention timed in place, through the shipped
    /// `attention(_:)` call and through the single-threadgroup kernel it
    /// replaced, on the visit's own staged rows. Everything else the walk
    /// asserts is inherited from the rollover case.
    ///
    /// Opt-in: one FP32 walk of 1,032 positions, ~13 minutes.
    /// `touch /tmp/dynamoe_inkling2_rollover_profile` to run it.
    func testWhereAPastTheWindowPositionSpendsItsTime() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_rollover_profile"),
            "opt-in: touch /tmp/dynamoe_inkling2_rollover_profile (one profiled walk)"
        )
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let seed = try tokenizer.encode(
            text: "The quick brown fox jumps over the lazy dog, and the dog does not mind it at all."
        ).map { Int($0) }

        let window = config.slidingWindowSize
        XCTAssertEqual(window, 1_024)
        let positions = window + 8
        let ids = (0..<positions).map { seed[$0 % seed.count] }

        let forward = try Inkling2CPUForward(
            config: config, weights: source,
            options: Inkling2ForwardOptions(maxPositions: positions, kvStorage: .float32)
        )
        let executor = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: deviceWeights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: positions, storage: .float32
        )
        defer {
            forward.visitRunner = nil
            forward.headRunner = nil
            executor.removeExpertArena()
        }
        // Capacity A/B seam. The test bundle's `UserDefaults.standard` is the
        // runner's own domain, NOT the app's, so `defaults write DRP.DynaMoE`
        // cannot reach this process (the arena profile case records the same
        // thing). A file carries the arm instead, is applied in process, and is
        // restored on the way out so one arm cannot leak into the next.
        let capacityArm = "/tmp/dynamoe_inkling2_arena_slots"
        let previousCapacityOverride = UserDefaults.standard.object(
            forKey: Inkling2ArenaCapacity.overrideDefaultsKey
        )
        if let raw = try? String(contentsOfFile: capacityArm, encoding: .utf8),
           let slots = Int(raw.trimmingCharacters(in: .whitespacesAndNewlines)),
           slots > 0 {
            UserDefaults.standard.set(
                slots, forKey: Inkling2ArenaCapacity.overrideDefaultsKey
            )
            print("\u{1F50E} [inkling2 where] capacity arm: \(slots) slot(s) from \(capacityArm)")
        }
        defer {
            if let previousCapacityOverride {
                UserDefaults.standard.set(
                    previousCapacityOverride,
                    forKey: Inkling2ArenaCapacity.overrideDefaultsKey
                )
            } else {
                UserDefaults.standard.removeObject(
                    forKey: Inkling2ArenaCapacity.overrideDefaultsKey
                )
            }
        }
        let arenaLine = try inkling2InstallExpertArenas(
            executor: executor, weights: deviceWeights, summary: summary,
            snapshot: snapshot, config: config, catalog: catalog,
            positions: positions, kvElementBytes: Inkling2KVStorage.float32.bytesPerElement
        )
        XCTAssertFalse(arenaLine.contains("no arena"), arenaLine)
        // The capacity is the variable an A/B over `dynamoe_inkling2_arena_slots`
        // changes, so the walk prints the line the install already composed
        // rather than leaving the reader to infer it from the counters.
        print("\u{1F50E} [inkling2 where] arena: " + arenaLine)

        // Slice 42's in-place arm: which BF16 projection form the walk
        // dispatches. `gemvForm` answers `wideGrid` for a decode step, and the
        // isolated A/B prices it at 3.0-11.2x a shape -- but an isolated probe is
        // not an in-place walk, so the form is a variable a run can hold still.
        // A file rather than a `defaults` key for the reason the capacity arm
        // records: the test bundle's domain is the runner's own.
        let formArm = "/tmp/dynamoe_inkling2_gemv_form"
        if let raw = try? String(contentsOfFile: formArm, encoding: .utf8),
           let form = Inkling2MetalForward.GemvForm(
               rawValue: raw.trimmingCharacters(in: .whitespacesAndNewlines)
           ) {
            executor.gemvFormOverride = form
            print("\u{1F50E} [inkling2 where] projection form arm: \(form.rawValue) from \(formArm)")
        }
        defer { executor.gemvFormOverride = nil }

        // Slice 43's in-place arm: how a dispatch's scalars travel. "buffer" is
        // the pre-slice-43 path -- one `MTLBuffer` per `constant` argument -- and
        // "inline" (the default) is `setBytes`. Same call sites, same
        // dispatches, so the delta IS the allocation.
        let bindArm = "/tmp/dynamoe_inkling2_bind_form"
        if let raw = try? String(contentsOfFile: bindArm, encoding: .utf8),
           raw.trimmingCharacters(in: .whitespacesAndNewlines) == "buffer" {
            executor.bindsScalarsThroughBuffers = true
            print("\u{1F50E} [inkling2 where] scalar bind arm: buffer from \(bindArm)")
        }

        // Slice 44's in-place arm: whether a visit's KV rows are copied into the
        // workspace before the attention reads them. "copy" is the pre-slice-44
        // path; the default binds the visit's own ring and maps rows to slots.
        // The ring, the appends and the bytes are identical either way, so the
        // delta IS the copy.
        let ringArm = "/tmp/dynamoe_inkling2_ring_form"
        if let raw = try? String(contentsOfFile: ringArm, encoding: .utf8),
           raw.trimmingCharacters(in: .whitespacesAndNewlines) == "copy" {
            executor.copiesRingsToTheWorkspace = true
            print("\u{1F50E} [inkling2 where] KV ring arm: copy from \(ringArm)")
        }

        // Slice 45's in-place arm: how the attention half is committed.
        // "twoCommits" keeps the device projections and restores the separate
        // front and tail buffers; "host" also restores the host projections,
        // which is the pre-slice-45 path exactly. Same rows, same appends, same
        // arithmetic, so the delta IS the fold.
        let attentionArm = "/tmp/dynamoe_inkling2_attention_form"
        if let raw = try? String(contentsOfFile: attentionArm, encoding: .utf8) {
            switch raw.trimmingCharacters(in: .whitespacesAndNewlines) {
            case "twoCommits":
                executor.foldsAttentionCommits = false
                print("\u{1F50E} [inkling2 where] attention arm: twoCommits from \(attentionArm)")
            case "host":
                executor.foldsAttentionCommits = false
                executor.computesAttentionStateOnDevice = false
                print("\u{1F50E} [inkling2 where] attention arm: host from \(attentionArm)")
            default:
                break
            }
        }
        defer {
            executor.foldsAttentionCommits = true
            executor.computesAttentionStateOnDevice = true
        }

        // Slice 46's in-place arm: where the MLP half's front runs. "host" is
        // the pre-slice path exactly -- the host's block read and message gate,
        // a command buffer of its own for the norm and router, its own wait,
        // and the host's residual add. Same rows, same routing, same
        // arithmetic, so the delta IS the fold.
        let mlpFrontArm = "/tmp/dynamoe_inkling2_mlp_form"
        if let raw = try? String(contentsOfFile: mlpFrontArm, encoding: .utf8),
           raw.trimmingCharacters(in: .whitespacesAndNewlines) == "host" {
            executor.foldsMLPFront = false
            print("\u{1F50E} [inkling2 where] MLP front arm: host from \(mlpFrontArm)")
        }
        defer { executor.foldsMLPFront = true }

        // Slice 47's in-place arm: where the attention half's input rule (the
        // three controller gates and the three input norms) runs. "host" is the
        // pre-slice path exactly -- three `host.messageGate` calls and three
        // host norms, staged by the attention half -- so the delta IS the fold.
        let gateArm = "/tmp/dynamoe_inkling2_gate_form"
        if let raw = try? String(contentsOfFile: gateArm, encoding: .utf8),
           raw.trimmingCharacters(in: .whitespacesAndNewlines) == "host" {
            executor.foldsMessageGates = false
            print("\u{1F50E} [inkling2 where] gate arm: host from \(gateArm)")
        }
        defer { executor.foldsMessageGates = true }

        // Slice 48's in-place arm: whether the expert mixture rides the attention
        // half's own commit. "twoCommits" is the pre-slice path exactly -- the
        // routing read-back, the host's slot resolution and a buffer of its own
        // with its own wait -- so the delta IS the fold. It needs a COMPLETE
        // fixed-map arena, which the install's preload provides; without one the
        // executor falls back to the two-commit path on its own.
        let mixtureArm = "/tmp/dynamoe_inkling2_mixture_form"
        if let raw = try? String(contentsOfFile: mixtureArm, encoding: .utf8),
           raw.trimmingCharacters(in: .whitespacesAndNewlines) == "twoCommits" {
            executor.foldsMixtureIntoAttentionHalf = false
            print("\u{1F50E} [inkling2 where] mixture arm: twoCommits from \(mixtureArm)")
        }
        defer { executor.foldsMixtureIntoAttentionHalf = true }

        // Slice 49's in-place arm: whether a position's whole schedule rides ONE
        // command buffer. "perVisit" is the pre-slice path exactly -- a commit
        // and a wait for every visit -- so the delta IS the loop.
        let positionArm = "/tmp/dynamoe_inkling2_position_form"
        var foldsPosition = true
        if let raw = try? String(contentsOfFile: positionArm, encoding: .utf8),
           raw.trimmingCharacters(in: .whitespacesAndNewlines) == "perVisit" {
            foldsPosition = false
            print("\u{1F50E} [inkling2 where] position arm: perVisit from \(positionArm)")
        }

        // Slice 36: the routing the walk actually asks the arenas for, recorded
        // so the eviction policy can be priced on it offline. Armed separately
        // from the profile because a policy needs the WHOLE walk's routing and
        // the profile is billed for the last 24 positions only.
        let captureMarker = "/tmp/dynamoe_inkling2_route_capture"
        if FileManager.default.fileExists(atPath: captureMarker) {
            executor.routingTrace = Inkling2RoutingTrace()
        }

        // The profile is billed only for the last 24 positions: the per-visit
        // dictionary work would otherwise ride 1,032 positions of a run whose
        // point is what the position costs.
        let profiledFrom = positions - 24
        forward.visitRunner = { layer, pass, hidden, blockStates, messages, position in
            executor.recordsVisitTiming = position >= profiledFrom
            return try executor.runVisit(
                layer: layer, pass: pass, hidden: hidden, blockStates: &blockStates,
                messages: messages, position: position, workspace: workspace
            )
        }
        if foldsPosition {
            forward.positionRunner = { position, embedding in
                executor.recordsVisitTiming = position >= profiledFrom
                return try executor.runPosition(
                    embedding, position: position, workspace: workspace,
                    profile: position >= profiledFrom ? executor.visitProfile : nil
                )
            }
        }
        forward.headRunner = { hidden in
            try executor.headLogits(hidden: hidden, workspace: workspace)
        }

        let began = DispatchTime.now().uptimeNanoseconds
        for (position, id) in ids.enumerated() {
            _ = try forward.forwardToken(token: UInt32(id), position: position)
        }
        let seconds = Double(DispatchTime.now().uptimeNanoseconds - began) / 1e9
        executor.recordsVisitTiming = false
        print(
            String(
                format: "\u{1F50E} [inkling2 where] %d positions in %.1f s = %.1f ms/position "
                    + "(profile on for the last %d)",
                positions, seconds, seconds * 1_000 / Double(positions), positions - profiledFrom
            )
        )
        // Slice 44's lazy rings: what the walk's reallocations cost, so the
        // whole-walk total can be read against the steady-state per-visit one.
        print(
            String(
                format: "\u{1F50E} [inkling2 where] KV rings: %d allocation(s), %.1f MB, %.1f ms "
                    + "across the walk",
                executor.ringAllocationStats.count,
                Double(executor.ringAllocationStats.bytes) / 1_048_576,
                Double(executor.ringAllocationStats.nanoseconds) / 1_000_000
            )
        )
        if let trace = executor.routingTrace {
            var header = Inkling2RoutingTrace.Header()
            header.capacities = executor.expertArenas.map(\.arena.capacity)
            header.slotBytes = executor.expertArenas.map(\.geometry.slotBytes)
            header.counters = executor.arenaStatistics
            header.admission = executor.expertArenas.map(\.arena.admission)
            header.scratchSlots = executor.expertArenas.map(\.arena.scratchSlots)
            let url = URL(fileURLWithPath: "/tmp/dynamoe_inkling2_route_trace")
            try trace.write(to: url, header: header)
            print(
                "\u{1F50E} [inkling2 where] routing trace: \(trace.requests.count) request(s), "
                    + "\(trace.unheld) on the mmap, capacities \(header.capacities), "
                    + "hits \(header.counters.map(\.hits)) misses \(header.counters.map(\.misses))"
            )
        }
        let profile = executor.visitProfile
        // The fold is a per-visit decision with a hard gate, so a run either
        // folded every visit or none -- and a run whose arm was the two-commit
        // path must have folded none. "Some" is the declaration being read as
        // permission, which is the failure this asserts against.
        if executor.foldsMixtureIntoAttentionHalf {
            XCTAssertEqual(
                profile.foldedMixtures, profile.visits,
                "the mixture must ride every visit's attention commit: the arena is a "
                    + "complete fixed map, so the gate cannot be the reason"
            )
        } else {
            XCTAssertEqual(profile.foldedMixtures, 0, "the two-commit arm folded the mixture")
        }
        print("\u{1F50E} [inkling2 where] " + profile.describe(label: "past the window"))
        print(
            "\u{1F50E} [inkling2 where] "
                + executor.visitProfile.describeTiming(label: "past the window")
        )
        // The host-only stage is the one bucket a kernel change cannot touch, so
        // its pieces are cut: which of them the 1.9 ms is decides whether the
        // next slice is bytes, a kernel or the cache.
        print(
            "\u{1F50E} [inkling2 where] "
                + executor.visitProfile.describeDetails(label: "past the window")
        )

        // Every visit's attention, timed in place on its own staged rows, in
        // both forms. Per POSITION, because that is the unit the walk's total is
        // in: the stage profile above says what share the attention kernel could
        // possibly be, and this says it in milliseconds the walk can be read
        // against.
        let position = positions - 1
        func best(_ rounds: Int = 3, _ encode: (MTLComputeCommandEncoder) throws -> Void) throws -> Double {
            var best = Double.greatestFiniteMagnitude
            for round in 0..<rounds {
                let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                try encode(encoder)
                encoder.endEncoding()
                let start = DispatchTime.now().uptimeNanoseconds
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                if let error = commandBuffer.error { throw error }
                let cpu = Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
                let gpu = (commandBuffer.gpuEndTime - commandBuffer.gpuStartTime) * 1_000
                if round > 0 { best = min(best, gpu > 0 ? gpu : cpu) }
            }
            return best
        }
        let singlePipeline = try XCTUnwrap(
            try device.makeComputePipelineState(
                function: XCTUnwrap(library.makeFunction(name: "inkling_attention_f32"))
            )
        )
        var splitPosition = 0.0
        var singlePosition = 0.0
        var windowedRows = 0
        for visit in forward.sequence.visits {
            let rows = try workspace.stage(visit)
            let isFull = visit.isFullAttention
            if !isFull { windowedRows = rows }
            let heads = isFull ? config.numAttentionHeads : config.swaNumAttentionHeads
            let kvHeads = isFull ? config.numKeyValueHeads : config.swaNumKeyValueHeads
            let headDim = isFull ? config.headDim : config.swaHeadDim
            let extent = isFull ? config.relExtent : config.slidingWindowSize
            splitPosition += try best { encoder in
                let arena = Inkling2ScalarArena(device: device)
                defer { arena.clear() }
                try executor.attention(
                    encoder: encoder, workspace: workspace, state: visit, rows: rows,
                    position: position, relative: workspace.relativeStates, bank: workspace.bank,
                    sink: workspace.sinkLogits, output: workspace.attentionOutput, arena: arena
                )
            }
            singlePosition += try best { encoder in
                let arena = Inkling2ScalarArena(device: device)
                defer { arena.clear() }
                encoder.setComputePipelineState(singlePipeline)
                encoder.setBuffer(workspace.query, offset: 0, index: 0)
                encoder.setBuffer(workspace.stagedKeys, offset: 0, index: 1)
                encoder.setBuffer(workspace.stagedValues, offset: 0, index: 2)
                encoder.setBuffer(workspace.relativeStates, offset: 0, index: 3)
                encoder.setBuffer(workspace.bank, offset: 0, index: 4)
                encoder.setBuffer(workspace.sinkLogits, offset: 0, index: 5)
                encoder.setBuffer(workspace.attentionOutput, offset: 0, index: 6)
                let scalars: [UInt32] = [
                    UInt32(heads), UInt32(heads / kvHeads), UInt32(headDim),
                    UInt32(kvHeads * headDim), UInt32(rows), UInt32(visit.windowStart),
                    UInt32(position), UInt32(config.dRel), UInt32(extent)
                ]
                for (index, value) in scalars.enumerated() {
                    encoder.setBuffer(arena.make(value), offset: 0, index: 7 + index)
                }
                encoder.setBuffer(workspace.scoreDump, offset: 0, index: 16)
                encoder.setBuffer(arena.make(false), offset: 0, index: 17)
                encoder.setThreadgroupMemoryLength(
                    (32 + rows) * MemoryLayout<Float>.stride, index: 0
                )
                encoder.dispatchThreadgroups(
                    MTLSize(width: heads, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                )
            }
        }
        print(String(
            format: "\u{1F50E} [inkling2 where] all %d visits' attention at %d windowed rows: "
                + "split %.1f ms/position (%.2f ms/visit), single-threadgroup %.1f ms/position "
                + "(%.2f ms/visit), %.2fx",
            forward.sequence.visits.count, windowedRows, splitPosition,
            splitPosition / Double(forward.sequence.visits.count), singlePosition,
            singlePosition / Double(forward.sequence.visits.count),
            singlePosition / splitPosition
        ))
        XCTAssertLessThan(
            splitPosition, singlePosition,
            "the split must be the faster form at this row count"
        )
        // The share the profile can see: the attention kernel is one piece of
        // `attentionTail`, so a visit's tail must be at least it.
        // A folded position bills the whole schedule, not a visit's tail: the
        // comparison is only meaningful on the per-visit arm, and the loop's own
        // line is printed instead.
        if !foldsPosition {
            let tail = executor.visitProfile.timing(.attentionTail).wallNanoseconds
            XCTAssertGreaterThan(
                Double(tail) / Double(max(1, executor.visitProfile.visits)) / 1_000_000,
                splitPosition / Double(forward.sequence.visits.count) / 2,
                "the profile's attention tail must be at least the attention kernel it bills"
            )
        } else {
            let schedule = executor.visitProfile.timing(.positionSchedule)
            XCTAssertGreaterThan(
                schedule.commits, 0, "the position loop commits at least one segment a position"
            )
            print(String(
                format: "\u{1F50E} [inkling2 where] position schedule: %d commit(s) over %d visit(s), "
                    + "%.3f ms a visit (encode %.3f, drain %.3f of which device %.3f)",
                schedule.commits, executor.visitProfile.visits,
                Double(schedule.wallNanoseconds) / Double(max(1, executor.visitProfile.visits)) / 1_000_000,
                Double(schedule.encodeNanoseconds) / 1_000_000,
                Double(schedule.drainNanoseconds) / 1_000_000,
                Double(schedule.deviceNanoseconds) / 1_000_000
            ))
        }
    }

    // MARK: The position budget after the weight-only FP8 projections

    /// The position budget, re-cut at the slice-57 head, in the form a turn
    /// runs.
    ///
    /// Slice 57 priced its store in the per-visit walk form at four positions
    /// and WITHOUT the expert arenas (51.57 -> 49.50 ms), because that is the
    /// form a paired probe can rotate cheaply. A turn does not run it: the app
    /// installs `positionRunner`, so the visits after a pass boundary ride one
    /// command buffer, and the 36.0 ms/position recorded at the slice-56 head
    /// was that schedule. A saving measured in the other form is a saving in an
    /// arm, not in the product.
    ///
    /// So this case re-cuts the budget with the store built:
    ///
    ///  1. the SHIPPED form over the journal's 1,032-position walk (past the
    ///     window), store on and off, one discarded warm-up per arm and then
    ///     three rotated pairs;
    ///  2. the per-visit form (no `positionRunner`, so a commit and a wait a
    ///     visit) over eight positions with the same arenas, so the form slice
    ///     57's probe used is quoted beside the one that ships;
    ///  3. the schedule's own clock, encode, drain, device and queue per
    ///     POSITION, which is where a device saving has to appear.
    ///
    /// The schedule is `numPasses` segments a position, not one: each pass
    /// restart reads the hidden back to compute the next pass's messages on the
    /// host, and a restart closes the buffer. That is why the commit count is
    /// asserted against the pass count rather than against one.
    ///
    /// Two controls, because a paired A/B on this machine needs both: a walk
    /// repeated on the SAME arm must be bit-identical (a digest of every
    /// position's logits), and the schedule's commit count must match the pass
    /// count, because a silent fall-back to a commit a visit would make the two
    /// arms incomparable and the count proves it did not happen.
    ///
    /// Opt-in: `touch /tmp/dynamoe_inkling2_position_recut`, `-O` only; about
    /// six minutes (eight 1,032-position walks).
    func testWhatThePositionBudgetIsAfterTheQuantizedProjections() throws {
        let marker = "/tmp/dynamoe_inkling2_position_recut"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("opt-in: touch \(marker) (the post-57 position budget)")
        }
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let seed = try tokenizer.encode(
            text: "The quick brown fox jumps over the lazy dog, and the dog does not mind it at all."
        ).map { Int($0) }
        let window = config.slidingWindowSize
        XCTAssertEqual(window, 1_024)
        let positions = window + 8
        let ids = (0..<positions).map { seed[$0 % seed.count] }

        let forward = try Inkling2CPUForward(
            config: config, weights: source,
            options: Inkling2ForwardOptions(maxPositions: positions, kvStorage: .float32)
        )
        let executor = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: deviceWeights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: positions, storage: .float32
        )
        defer {
            forward.visitRunner = nil
            forward.positionRunner = nil
            forward.headRunner = nil
            executor.removeExpertArena()
        }
        let arenaLine = try inkling2InstallExpertArenas(
            executor: executor, weights: deviceWeights, summary: summary,
            snapshot: snapshot, config: config, catalog: catalog,
            positions: positions, kvElementBytes: Inkling2KVStorage.float32.bytesPerElement
        )
        XCTAssertFalse(arenaLine.contains("no arena"), arenaLine)
        print("\u{1F50E} [inkling2 recut] arena: " + arenaLine)

        // The store the app builds, through the app's own entry point: a probe
        // that quantized its own copy would not prove what a load pays.
        let store = try Inkling2QuantizedProjections.build(
            device: device, queue: queue, library: library,
            weights: deviceWeights, config: config
        )
        XCTAssertGreaterThan(store.bytes, 0)
        for role in Inkling2QuantizedProjections.roles {
            XCTAssertTrue(
                store.entry(role, layer: 0) != nil, "\(role.rawValue) layer 0 is missing"
            )
        }
        print(String(
            format: "\u{1F50E} [inkling2 recut] store: %d MB in %.0f ms over %d role(s) x %d layer(s)",
            store.bytes / 1_048_576, store.seconds * 1_000,
            Inkling2QuantizedProjections.roles.count, config.numHiddenLayers
        ))

        forward.headRunner = { hidden in
            try executor.headLogits(hidden: hidden, workspace: workspace)
        }

        // A digest of every position's logits: the repeat control cannot be a
        // token count (both arms walk the same teacher-forced ids) and one
        // position's row would miss a defect that moves only part of the walk.
        func mix(_ row: [Float], into hash: inout UInt64) {
            for value in row {
                hash = (hash ^ UInt64(value.bitPattern)) &* 1_099_511_628_211
            }
        }

        let profiledPositions = 24
        let profiledFrom = positions - profiledPositions

        /// One walk in the SHIPPED form: `runPosition` for every position, from
        /// a fresh sequence. `profiled` bills the last 24 positions.
        func longWalk(
            store: Inkling2QuantizedProjections?, profiled: Bool
        ) throws -> (ms: Double, digest: UInt64, scheduleMs: Double, table: String?, commits: Int) {
            executor.quantizedProjections = store
            forward.reset()
            forward.visitRunner = nil
            forward.positionRunner = { position, embedding in
                try executor.runPosition(
                    embedding, position: position, workspace: workspace,
                    profile: profiled && position >= profiledFrom ? executor.visitProfile : nil
                )
            }
            executor.visitProfile.reset()
            var hash: UInt64 = 14_695_981_039_346_656_037
            let began = DispatchTime.now().uptimeNanoseconds
            for (position, id) in ids.enumerated() {
                mix(try forward.forwardToken(token: UInt32(id), position: position), into: &hash)
            }
            let ms = Double(DispatchTime.now().uptimeNanoseconds - began) / 1e6 / Double(positions)
            let schedule = executor.visitProfile.timing(.positionSchedule)
            let count = Double(profiledPositions)
            let scheduleMs = profiled
                ? Double(schedule.wallNanoseconds) / count / 1_000_000
                : 0
            let table: String? = profiled
                ? String(
                    format: "schedule %.2f ms/position = encode %.2f + drain %.2f "
                        + "(device %.2f, queue %.2f) + %.2f between commit and wait",
                    scheduleMs,
                    Double(schedule.encodeNanoseconds) / count / 1_000_000,
                    Double(schedule.drainNanoseconds) / count / 1_000_000,
                    Double(schedule.deviceNanoseconds) / count / 1_000_000,
                    Double(schedule.queueWaitNanoseconds) / count / 1_000_000,
                    Double(schedule.hostNanoseconds) / count / 1_000_000
                )
                : nil
            return (ms, hash, scheduleMs, table, schedule.commits)
        }

        /// One walk in the per-visit form: a commit and a wait a visit (slice
        /// 49's pre-fold arm), from a fresh sequence.
        func visitWalk(store: Inkling2QuantizedProjections?) throws -> (ms: Double, table: String) {
            executor.quantizedProjections = store
            forward.reset()
            forward.positionRunner = nil
            forward.visitRunner = { layer, pass, hidden, blockStates, messages, position in
                try executor.runVisit(
                    layer: layer, pass: pass, hidden: hidden, blockStates: &blockStates,
                    messages: messages, position: position, workspace: workspace
                )
            }
            executor.recordsVisitTiming = true
            executor.visitProfile.reset()
            let count = 8
            let began = DispatchTime.now().uptimeNanoseconds
            for position in 0..<count {
                _ = try forward.forwardToken(token: UInt32(ids[position]), position: position)
            }
            let ms = Double(DispatchTime.now().uptimeNanoseconds - began) / 1e6 / Double(count)
            executor.recordsVisitTiming = false
            XCTAssertGreaterThan(executor.visitProfile.visits, 0)
            XCTAssertEqual(
                executor.visitProfile.visits % count, 0,
                "a per-visit walk closes a whole number of visits a position"
            )
            return (ms, executor.visitProfile.describeTiming(label: "per visit"))
        }

        // One discarded walk per arm: the first pass in a young process is
        // faster for being first, which would hand the win to whichever arm ran
        // first ("DSV4.1 #53"). Each arm's own first dispatch and first read
        // are absorbed here rather than in a measured pair.
        _ = try longWalk(store: nil, profiled: false)
        _ = try longWalk(store: store, profiled: false)

        var offDigests: Set<UInt64> = []
        var onDigests: Set<UInt64> = []
        var pairs: [(off: Double, on: Double)] = []
        for round in 0..<3 {
            let offFirst = round % 2 == 0
            let first = try longWalk(store: offFirst ? nil : store, profiled: round == 0)
            let second = try longWalk(store: offFirst ? store : nil, profiled: round == 0)
            let off = offFirst ? first : second
            let on = offFirst ? second : first
            offDigests.insert(off.digest)
            onDigests.insert(on.digest)
            pairs.append((off: off.ms, on: on.ms))
            print(String(
                format: "\u{1F50E} [inkling2 recut] round %d: bf16 %.2f ms, fp8 %.2f ms, %.2f ms",
                round, off.ms, on.ms, off.ms - on.ms
            ))
            if let table = off.table {
                print("\u{1F50E} [inkling2 recut] bf16 " + table)
                XCTAssertEqual(
                    off.commits, profiledPositions * config.numPasses,
                    "the shipped schedule must close one segment a pass, not one a visit"
                )
            }
            if let table = on.table {
                print("\u{1F50E} [inkling2 recut] fp8  " + table)
                XCTAssertEqual(on.commits, profiledPositions * config.numPasses)
            }
        }
        XCTAssertEqual(
            offDigests.count, 1, "a repeated bf16 walk must be bit-identical"
        )
        XCTAssertEqual(
            onDigests.count, 1, "a repeated fp8 walk must be bit-identical"
        )

        var visitPairs: [(off: Double, on: Double)] = []
        var visitTable: String?
        for round in 0..<3 {
            let offFirst = round % 2 == 0
            let first = try visitWalk(store: offFirst ? nil : store)
            let second = try visitWalk(store: offFirst ? store : nil)
            let off = offFirst ? first : second
            let on = offFirst ? second : first
            if round == 0 { visitTable = off.table }
            visitPairs.append((off: off.ms, on: on.ms))
            print(String(
                format: "\u{1F50E} [inkling2 recut] per visit round %d: bf16 %.2f ms, fp8 %.2f ms, "
                    + "%.2f ms",
                round, off.ms, on.ms, off.ms - on.ms
            ))
        }
        if let visitTable {
            print("\u{1F50E} [inkling2 recut] per visit " + visitTable)
        }

        let savings = pairs.map { $0.off - $0.on }.sorted()
        let median = savings[savings.count / 2]
        let meanOff = pairs.map { $0.off }.reduce(0, +) / Double(pairs.count)
        let meanOn = pairs.map { $0.on }.reduce(0, +) / Double(pairs.count)
        print(String(
            format: "\u{1F50E} [inkling2 recut] the shipped schedule: %.2f -> %.2f ms/position, "
                + "saving %.2f ms (%.1f%%), paired spread %.2f...%.2f",
            meanOff, meanOn, median, 100 * median / meanOff, savings.first ?? 0, savings.last ?? 0
        ))
        let visitSavings = visitPairs.map { $0.off - $0.on }.sorted()
        let visitMedian = visitSavings[visitSavings.count / 2]
        let visitOff = visitPairs.map { $0.off }.reduce(0, +) / Double(visitPairs.count)
        let visitOn = visitPairs.map { $0.on }.reduce(0, +) / Double(visitPairs.count)
        print(String(
            format: "\u{1F50E} [inkling2 recut] the per-visit form: %.2f -> %.2f ms/position, "
                + "saving %.2f ms (%.1f%%)",
            visitOff, visitOn, visitMedian, 100 * visitMedian / visitOff
        ))
        XCTAssertGreaterThan(
            median, 0,
            "the store must not cost the shipped schedule a position: "
                + String(format: "%.2f -> %.2f ms", meanOff, meanOn)
        )
    }

    // MARK: Where a position's host encode goes

    /// The 4.29-4.65 ms of host encode slice 58 left in the shipped schedule,
    /// cut into the leaves a change can move.
    ///
    /// The position loop bills ONE encode per segment, which is host time
    /// between opening a command buffer and committing it. A dispatch is
    /// 0.09-0.19 us of that (slice 55), so the 1,809 dispatches a position are
    /// 0.16-0.34 ms and the rest is staging, lookups and encoding -- and which
    /// of those it is decides the fix. So this case arms
    /// `Inkling2EncodeCensus` over the last 24 positions of the journal's
    /// 1,032-position walk and prints each section per position beside the
    /// encode it was billed inside, with the remainder as the residue.
    ///
    /// The walk is the SHIPPED form: `runPosition` for every position, the FP8
    /// store built by the app's own entry point, and the whole-set expert arena
    /// installed, so the table is in the regime every number since slice 49 was
    /// taken in. The dispatch census is armed for the same positions, because a
    /// section table that cannot say how many dispatches the encode issued
    /// could not separate "fewer leaves" from "fewer launches".
    ///
    /// Since slice 61 this table has TWO leaves: `catalogLookups` (1,510 calls,
    /// down from 2,086 because the bank header absorbed the 96 resolves x 6
    /// lookups) and `stagedArrays`. `expertBanks` and `hostMatrices` bill
    /// nothing in the shipped form and are asserted so. Read the `catalogLookups`
    /// figure with its own instrument in mind: the census costs two clock reads
    /// a call, which at 1,510 calls is most of the 0.07 ms it reports.
    ///
    /// Three controls, because a census that bills nothing looks like a census
    /// that found nothing: every section must have billed at least one call,
    /// the sections must sum to no more than the encode they lived inside (a
    /// section that bills past it is timing something outside the segment), and
    /// the encode itself must be positive.
    ///
    /// Opt-in: `touch /tmp/dynamoe_inkling2_encode_census`, `-O` only; about
    /// 40 s (one 1,032-position walk).
    func testWhatAPositionEncodeIsMadeOf() throws {
        let marker = "/tmp/dynamoe_inkling2_encode_census"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("opt-in: touch \(marker) (the host encode census)")
        }
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let seed = try tokenizer.encode(
            text: "The quick brown fox jumps over the lazy dog, and the dog does not mind it at all."
        ).map { Int($0) }
        let window = config.slidingWindowSize
        XCTAssertEqual(window, 1_024)
        let positions = window + 8
        let ids = (0..<positions).map { seed[$0 % seed.count] }

        let forward = try Inkling2CPUForward(
            config: config, weights: source,
            options: Inkling2ForwardOptions(maxPositions: positions, kvStorage: .float32)
        )
        let executor = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: deviceWeights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: positions, storage: .float32
        )
        defer {
            forward.visitRunner = nil
            forward.positionRunner = nil
            forward.headRunner = nil
            executor.removeExpertArena()
            Inkling2EncodeCensus.isEnabled = false
            executor.countsDispatches = false
        }
        let arenaLine = try inkling2InstallExpertArenas(
            executor: executor, weights: deviceWeights, summary: summary,
            snapshot: snapshot, config: config, catalog: catalog,
            positions: positions, kvElementBytes: Inkling2KVStorage.float32.bytesPerElement
        )
        XCTAssertFalse(arenaLine.contains("no arena"), arenaLine)
        let store = try Inkling2QuantizedProjections.build(
            device: device, queue: queue, library: library,
            weights: deviceWeights, config: config
        )
        executor.quantizedProjections = store
        forward.headRunner = { hidden in
            try executor.headLogits(hidden: hidden, workspace: workspace)
        }

        let profiledPositions = 24
        let profiledFrom = positions - profiledPositions
        forward.reset()
        forward.visitRunner = nil
        forward.positionRunner = { position, embedding in
            try executor.runPosition(
                embedding, position: position, workspace: workspace,
                profile: position >= profiledFrom ? executor.visitProfile : nil
            )
        }
        executor.visitProfile.reset()
        executor.resetDispatchCensus()
        let began = DispatchTime.now().uptimeNanoseconds
        for (position, id) in ids.enumerated() {
            // Arm both censuses for the measured positions and nowhere else: a
            // section bill inside the walk's own setup would be divided by 24
            // and read as per-position cost.
            if position == profiledFrom {
                Inkling2EncodeCensus.shared.reset()
                Inkling2EncodeCensus.isEnabled = true
                executor.countsDispatches = true
                executor.resetDispatchCensus()
            }
            _ = try forward.forwardToken(token: UInt32(id), position: position)
        }
        Inkling2EncodeCensus.isEnabled = false
        executor.countsDispatches = false
        let ms = Double(DispatchTime.now().uptimeNanoseconds - began) / 1e6 / Double(positions)
        let schedule = executor.visitProfile.timing(.positionSchedule)
        let count = Double(profiledPositions)
        let encodeMs = Double(schedule.encodeNanoseconds) / count / 1_000_000
        let census = Inkling2EncodeCensus.shared
        print(String(
            format: "\u{1F50E} [inkling2 encode] %.2f ms/position over %d positions; "
                + "schedule %.2f = encode %.2f + drain %.2f (device %.2f)",
            ms, positions,
            Double(schedule.wallNanoseconds) / count / 1_000_000,
            encodeMs,
            Double(schedule.drainNanoseconds) / count / 1_000_000,
            Double(schedule.deviceNanoseconds) / count / 1_000_000
        ))
        print("\u{1F50E} [inkling2 encode] " + census.describe(label: "shipped", positions: profiledPositions))
        print(String(
            format: "\u{1F50E} [inkling2 encode] %d dispatches/position in the shipped form; "
                + "staging pool %d reuse(s) and %d allocation(s) over the whole walk",
            executor.dispatchCensus / profiledPositions,
            executor.stagingPool.reuses, executor.stagingPool.allocations
        ))
        var billed: UInt64 = 0
        for section in Inkling2EncodeSection.allCases {
            // The two sections the shipped path no longer takes (slice 61): the
            // bank resolve is a header lookup, and the amax/denominator
            // matrices it read are read WITH the header, once per (role, layer)
            // and not per position -- so neither bills a call in a walk. They
            // are asserted ABSENT rather than skipped, so a header that stopped
            // being consulted shows up here as a bill and not as a silence.
            if section == .expertBanks || section == .hostMatrices {
                XCTAssertNil(
                    census.entries[section],
                    "\(section.rawValue) bills again: the shipped path stopped taking it in slice 61"
                )
                continue
            }
            XCTAssertNotNil(
                census.entries[section],
                "the census must bill \(section.rawValue), or it measured nothing"
            )
            billed += census.entries[section]?.nanoseconds ?? 0
        }
        let billedMs = Double(billed) / count / 1_000_000
        print(String(
            format: "\u{1F50E} [inkling2 encode] billed %.3f of the %.3f ms encode (%.0f%%), "
                + "residue %.3f ms/position (binds, dispatches, blits, host loops)",
            billedMs, encodeMs, encodeMs > 0 ? 100 * billedMs / encodeMs : 0,
            encodeMs - billedMs
        ))
        XCTAssertGreaterThan(encodeMs, 0, "the schedule must have an encode to cut")
        XCTAssertLessThanOrEqual(
            billedMs, encodeMs,
            "the sections cannot bill more than the encode they lived inside"
        )
    }

    /// The `encode` figure out of a `schedule %.2f = encode %.2f + drain %.2f`
    /// row, so a probe asserts on the number it printed.
    static func encodeMilliseconds(_ schedule: String) -> Double {
        guard let range = schedule.range(of: "encode ") else { return 0 }
        let rest = schedule[range.upperBound...]
        guard let end = rest.range(of: " ") else { return 0 }
        return Double(rest[rest.startIndex..<end.lowerBound]) ?? 0
    }

    // MARK: The encode's staging

    /// The staging pool's contract, on the device and with no weights: a buffer
    /// is reused only after `clear()` (which every production path calls after
    /// its wait), only at the SAME length, and always carrying the new bytes --
    /// a stale-copy bug here would feed a kernel the previous tenant's values.
    func testTheStagingPoolReusesOnlyAFinishedBufferOfTheSameLength() throws {
        let (device, _, _) = try environment()
        let pool = Inkling2StagingPool()
        let arena = Inkling2ScalarArena(device: device)
        arena.stagingPool = pool
        let first: [Float] = [1, 2, 3, 4]
        guard let one = arena.make(staging: first) else {
            return XCTFail("could not stage the first array")
        }
        XCTAssertEqual(pool.allocations, 1)
        XCTAssertEqual(pool.reuses, 0, "nothing is free to reuse before a clear")
        let pointer = one.contents().bindMemory(to: Float.self, capacity: 4)
        XCTAssertEqual((0..<4).map { pointer[$0] }, [1, 2, 3, 4])
        arena.clear()

        // The same length takes the finished buffer, and the new bytes land in
        // it. A pool that handed back the old contents would pass a `reuses`
        // count and fail here.
        let second: [Float] = [5, 6, 7, 8]
        guard let two = arena.make(staging: second) else {
            return XCTFail("could not stage the second array")
        }
        XCTAssertEqual(pool.reuses, 1, "the cleared buffer must be taken again")
        XCTAssertEqual(pool.allocations, 1, "a reuse must not allocate")
        XCTAssertTrue(one === two, "the pool should hand back the same buffer")
        let secondPointer = two.contents().bindMemory(to: Float.self, capacity: 4)
        XCTAssertEqual(
            (0..<4).map { secondPointer[$0] }, second,
            "a reused staging buffer must carry the new bytes"
        )

        // A different length allocates rather than reusing a short buffer.
        arena.clear()
        guard arena.make(staging: [Float](repeating: 0.5, count: 8)) != nil else {
            return XCTFail("could not stage the wider array")
        }
        XCTAssertEqual(pool.allocations, 2, "a different length is not a reuse")
        XCTAssertEqual(pool.reuses, 1)

        // An EMPTY staging never takes a pooled buffer: its bytes are the
        // previous tenant's, and a reader that trusts "zeroed" would meet them.
        arena.clear()
        guard let empty = arena.make(staging: [Float]()) else {
            return XCTFail("could not stage an empty array")
        }
        XCTAssertEqual(pool.reuses, 1, "an empty staging must not take a pooled buffer")
        XCTAssertEqual(pool.allocations, 3)
        XCTAssertEqual(
            empty.contents().bindMemory(to: Float.self, capacity: 1)[0], 0,
            "an empty staging is a zeroed element"
        )

        // An arena a caller constructs itself has no pool, which is what keeps
        // every test and the A/B's other arm on the old alloc-per-call path.
        let bare = Inkling2ScalarArena(device: device)
        XCTAssertNil(bare.stagingPool, "a directly constructed arena has no pool")
        _ = bare.make(staging: first)
        bare.clear()
        _ = bare.make(staging: first)
    }

    /// The staged-constant cache's contract: one `make` per (role, layer) no
    /// matter how many visits ask, a different role or layer is a different
    /// entry, and a THROW is not cached.
    func testTheStagedConstantStoreStagesEachRoleAndLayerOnce() throws {
        let (device, _, _) = try environment()
        let store = Inkling2StagedConstantStore()
        var built = 0
        func make() throws -> MTLBuffer {
            built += 1
            guard let buffer = device.makeBuffer(
                length: 64, options: .storageModeShared
            ) else { throw Inkling2ForwardError.unsupported("no buffer") }
            return buffer
        }
        let first = try store.buffer(.attnKSconvWeight, layer: 0, make: make)
        let second = try store.buffer(.attnKSconvWeight, layer: 0, make: make)
        XCTAssertTrue(first === second, "the same role and layer is the same buffer")
        XCTAssertEqual(store.makes, 1)
        XCTAssertEqual(built, 1, "a cached ask must not stage again")

        _ = try store.buffer(.attnKSconvWeight, layer: 1, make: make)
        XCTAssertEqual(store.makes, 2, "a different LAYER is a different entry")
        _ = try store.buffer(.mlpSconv, layer: 0, make: make)
        XCTAssertEqual(store.makes, 3, "a different ROLE is a different entry")

        // A throw must leave nothing behind: the next ask stages again.
        do {
            _ = try store.buffer(.attnSconv, layer: 5) {
                throw Inkling2ForwardError.unsupported("staging failed")
            }
            XCTFail("the throwing make should have thrown")
        } catch {}
        XCTAssertEqual(store.makes, 3, "a failed staging is not cached")
        _ = try store.buffer(.attnSconv, layer: 5, make: make)
        XCTAssertEqual(store.makes, 4, "a retry after a failure must stage")

        store.reset()
        _ = try store.buffer(.attnKSconvWeight, layer: 0, make: make)
        XCTAssertEqual(store.makes, 1, "reset drops every entry")
    }

    // MARK: What caching the staged constants is worth

    /// Slice 59's paired A/B: the shipped position with the staged-constant
    /// cache and the staging pool, against the same position with both seams
    /// OFF (which is exactly the pre-slice-59 path).
    ///
    /// The census that opened the slice measured the mechanism in one arm
    /// (`stagedArrays` 2.174 of a 4.20 ms encode); this case measures what it is
    /// worth to a POSITION, in one process, with the arm order rotated, because
    /// a number from another process is not a comparison on this machine
    /// (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #53").
    ///
    /// The control is arithmetic rather than a count: both arms stage the same
    /// bytes, so every walk's digest of all 1,032 positions' logits must be
    /// identical, and a cache key that mixed two roles or a pool that handed
    /// back stale bytes would move them.
    ///
    /// Opt-in: `touch /tmp/dynamoe_inkling2_encode_shrink`, `-O` only; about
    /// four minutes (eight 1,032-position walks).
    func testWhatCachingTheStagedConstantsIsWorthToAPosition() throws {
        let marker = "/tmp/dynamoe_inkling2_encode_shrink"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("opt-in: touch \(marker) (the staged-constant A/B)")
        }
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let seed = try tokenizer.encode(
            text: "The quick brown fox jumps over the lazy dog, and the dog does not mind it at all."
        ).map { Int($0) }
        let window = config.slidingWindowSize
        XCTAssertEqual(window, 1_024)
        let positions = window + 8
        let ids = (0..<positions).map { seed[$0 % seed.count] }

        let forward = try Inkling2CPUForward(
            config: config, weights: source,
            options: Inkling2ForwardOptions(maxPositions: positions, kvStorage: .float32)
        )
        let executor = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: deviceWeights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: positions, storage: .float32
        )
        defer {
            forward.visitRunner = nil
            forward.positionRunner = nil
            forward.headRunner = nil
            executor.removeExpertArena()
            Inkling2EncodeCensus.isEnabled = false
        }
        _ = try inkling2InstallExpertArenas(
            executor: executor, weights: deviceWeights, summary: summary,
            snapshot: snapshot, config: config, catalog: catalog,
            positions: positions, kvElementBytes: Inkling2KVStorage.float32.bytesPerElement
        )
        executor.quantizedProjections = try Inkling2QuantizedProjections.build(
            device: device, queue: queue, library: library,
            weights: deviceWeights, config: config
        )
        forward.headRunner = { hidden in
            try executor.headLogits(hidden: hidden, workspace: workspace)
        }

        let profiledPositions = 24
        let profiledFrom = positions - profiledPositions
        func mix(_ row: [Float], into hash: inout UInt64) {
            for value in row {
                hash = (hash ^ UInt64(value.bitPattern)) &* 1_099_511_628_211
            }
        }

        /// One walk with both seams at `cached`. The census and the schedule
        /// profile are armed over the last 24 positions.
        func walk(cached: Bool) throws -> (ms: Double, digest: UInt64, table: String, commits: Int) {
            executor.cachesStagedConstants = cached
            executor.reusesStagingBuffers = cached
            forward.reset()
            forward.visitRunner = nil
            forward.positionRunner = { position, embedding in
                try executor.runPosition(
                    embedding, position: position, workspace: workspace,
                    profile: position >= profiledFrom ? executor.visitProfile : nil
                )
            }
            executor.visitProfile.reset()
            var hash: UInt64 = 14_695_981_039_346_656_037
            let began = DispatchTime.now().uptimeNanoseconds
            for (position, id) in ids.enumerated() {
                if position == profiledFrom {
                    Inkling2EncodeCensus.shared.reset()
                    Inkling2EncodeCensus.isEnabled = true
                }
                mix(try forward.forwardToken(token: UInt32(id), position: position), into: &hash)
            }
            Inkling2EncodeCensus.isEnabled = false
            let ms = Double(DispatchTime.now().uptimeNanoseconds - began) / 1e6 / Double(positions)
            let schedule = executor.visitProfile.timing(.positionSchedule)
            let count = Double(profiledPositions)
            let staged = Inkling2EncodeCensus.shared.entries[.stagedArrays]
            let table = String(
                format: "schedule %.2f = encode %.2f + drain %.2f (device %.2f); "
                    + "staged arrays %.3f ms (%.0f calls)",
                Double(schedule.wallNanoseconds) / count / 1_000_000,
                Double(schedule.encodeNanoseconds) / count / 1_000_000,
                Double(schedule.drainNanoseconds) / count / 1_000_000,
                Double(schedule.deviceNanoseconds) / count / 1_000_000,
                Double(staged?.nanoseconds ?? 0) / count / 1_000_000,
                Double(staged?.calls ?? 0) / count
            )
            return (ms, hash, table, schedule.commits)
        }

        // One discarded walk per arm: the first pass in a young process is
        // faster for being first ("DSV4.1 #53").
        _ = try walk(cached: true)
        _ = try walk(cached: false)

        var digests: Set<UInt64> = []
        var pairs: [(off: Double, on: Double)] = []
        for round in 0..<3 {
            let offFirst = round % 2 == 0
            let first = try walk(cached: offFirst)
            let second = try walk(cached: !offFirst)
            let off = offFirst ? second : first
            let on = offFirst ? first : second
            digests.insert(first.digest)
            digests.insert(second.digest)
            pairs.append((off: off.ms, on: on.ms))
            print(String(
                format: "\u{1F50E} [inkling2 encode shrink] round %d: uncached %.2f ms, "
                    + "cached %.2f ms, saving %.2f ms",
                round, off.ms, on.ms, off.ms - on.ms
            ))
            if round == 0 {
                print("\u{1F50E} [inkling2 encode shrink] uncached " + off.table)
                print("\u{1F50E} [inkling2 encode shrink] cached   " + on.table)
                XCTAssertEqual(
                    off.commits, profiledPositions * config.numPasses,
                    "both arms run the shipped schedule: one segment a pass"
                )
                XCTAssertEqual(on.commits, profiledPositions * config.numPasses)
            }
        }
        XCTAssertEqual(
            digests.count, 1,
            "both arms stage the same bytes, so every walk's logits must be identical"
        )
        let savings = pairs.map { $0.off - $0.on }.sorted()
        let median = savings[savings.count / 2]
        let meanOff = pairs.map { $0.off }.reduce(0, +) / Double(pairs.count)
        let meanOn = pairs.map { $0.on }.reduce(0, +) / Double(pairs.count)
        print(String(
            format: "\u{1F50E} [inkling2 encode shrink] the position: %.2f -> %.2f ms, "
                + "saving %.2f ms (%.1f%%), paired spread %.2f...%.2f",
            meanOff, meanOn, median, 100 * median / meanOff, savings.first ?? 0, savings.last ?? 0
        ))
        XCTAssertGreaterThan(
            median, 0,
            "caching the staged constants must not cost a position: "
                + String(format: "%.2f -> %.2f ms", meanOff, meanOn)
        )
    }

    // MARK: What the attention family is made of

    /// Slice 41 left the position at 109.2 ms and named the attention FAMILY the
    /// largest block at 54.2 ms (49.6%), but that figure is three stage WALLS --
    /// `attentionFront` 0.43, `attentionState` 0.19 and `attentionTail` 0.51 a
    /// visit -- and a wall is encode + drain + host. Only `device` inside the
    /// drain is arithmetic, and inside that window five projections and a
    /// hand-written kernel sit side by side. So the wall cannot say whether the
    /// next lever is a kernel, a submission or a copy, and this case prices the
    /// PIECES instead of arguing about the sum.
    ///
    /// Two measurements in one process:
    ///
    ///  * a short walk with the profile armed on EVERY position, so each stage's
    ///    device window is measured at the row count the pieces are timed at;
    ///  * every dispatch those two committing buffers encode, timed in place on
    ///    the real executor and the checkpoint's own weights -- with the five
    ///    projections in BOTH BF16 forms, rotated round by round, because the
    ///    arm that runs first on an idle GPU wins on clock ramp alone
    ///    (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #53").
    ///
    /// The projections are the point. Slice 41's arithmetic leaves them at
    /// 107-177 GB/s against the 358 the head was measured at on this same
    /// machine, so either the one-thread-per-row form is the defect or the
    /// windows are mostly something else.
    ///
    /// Opt-in: 48 positions plus ~40 s of piece timing.
    /// `touch /tmp/dynamoe_inkling2_attention_attribution` to run it.
    func testWhatTheAttentionFamilysTimeIsMadeOfOnThePublishedCheckpoint() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_attention_attribution"),
            "opt-in: touch /tmp/dynamoe_inkling2_attention_attribution (the attention piece table)"
        )
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let summary = try inkling2MetalReadySummary(try engine.getSummary())
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let seed = try tokenizer.encode(
            text: "The quick brown fox jumps over the lazy dog, and the dog does not mind it at all."
        ).map { Int($0) }

        // A short walk: the pieces below are timed on real weights and real
        // visit states, and every stage's window is at the walk's row count.
        let positions = 48
        let forward = try Inkling2CPUForward(
            config: config, weights: source,
            options: Inkling2ForwardOptions(maxPositions: positions, kvStorage: .float32)
        )
        let executor = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: deviceWeights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: positions, storage: .float32
        )
        defer {
            forward.visitRunner = nil
            forward.headRunner = nil
            executor.removeExpertArena()
            executor.gemvFormOverride = nil
        }
        forward.visitRunner = { layer, pass, hidden, blockStates, messages, position in
            executor.recordsVisitTiming = true
            return try executor.runVisit(
                layer: layer, pass: pass, hidden: hidden, blockStates: &blockStates,
                messages: messages, position: position, workspace: workspace
            )
        }
        forward.headRunner = { hidden in
            try executor.headLogits(hidden: hidden, workspace: workspace)
        }
        let ids = (0..<positions).map { seed[$0 % seed.count] }
        let began = DispatchTime.now().uptimeNanoseconds
        for (position, id) in ids.enumerated() {
            _ = try forward.forwardToken(token: UInt32(id), position: position)
        }
        let seconds = Double(DispatchTime.now().uptimeNanoseconds - began) / 1e9
        executor.recordsVisitTiming = false
        let visits = forward.sequence.visits
        let profiles = executor.visitProfile
        let visitCount = max(1, profiles.visits)
        print(
            String(
                format: "\u{1F50E} [inkling2 attribution] %d positions in %.1f s = "
                    + "%.1f ms/position, %d visit(s) profiled",
                positions, seconds, seconds * 1_000 / Double(positions), profiles.visits
            )
        )
        print("\u{1F50E} [inkling2 attribution] " + profiles.describe(label: "piece table"))
        print("\u{1F50E} [inkling2 attribution] " + profiles.describeTiming(label: "piece table"))

        let heads = config.numAttentionHeads
        let kvHeads = config.numKeyValueHeads
        let headDim = config.headDim
        let hidden = config.hiddenSize
        // The dynamic convolution taps exist only on a global layer, so the
        // convolution arms must read one; a local layer would ask the weight
        // source for a tensor this checkpoint does not publish.
        let fullLayer = (0..<config.numHiddenLayers).first { !config.isLocalLayer($0) } ?? 0
        let windowedVisit = visits.first { !$0.isFullAttention }
        let attentionVisit = windowedVisit ?? visits[0]
        let attentionRows = try workspace.stage(attentionVisit)

        // One dispatch, in place, on its own command buffer. The GPU window is
        // the measurement; a host encode that happens to be expensive does not
        // reach it, and the first round is discarded.
        func timed(
            rounds: Int = 5,
            _ encode: (MTLComputeCommandEncoder, Inkling2ScalarArena) throws -> Void
        ) throws -> Double {
            var best = Double.greatestFiniteMagnitude
            for round in 0..<rounds {
                let arena = Inkling2ScalarArena(device: device)
                let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                // A dispatch that throws must still end its encoder: Metal asserts
                // on release, and that assertion is a process abort rather than an
                // error a caller can read (the same rule `runVisit` follows).
                var ended = false
                defer {
                    if !ended { encoder.endEncoding() }
                    arena.clear()
                }
                try encode(encoder, arena)
                encoder.endEncoding()
                ended = true
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                if let error = commandBuffer.error { throw error }
                let gpu = (commandBuffer.gpuEndTime - commandBuffer.gpuStartTime) * 1_000
                if round > 0, gpu > 0 { best = min(best, gpu) }
            }
            return best
        }

        // MARK: The projections, in both forms
        struct Projection {
            let name: String
            let role: Inkling2TensorRole
            let rows: Int
            let columns: Int
            let input: MTLBuffer
            let output: MTLBuffer
        }
        let projections = [
            Projection(name: "attn.wq_du", role: .attnWqDu, rows: heads * headDim,
                       columns: hidden, input: workspace.queryInput, output: workspace.query),
            Projection(name: "attn.wk_dv", role: .attnWkDv, rows: kvHeads * headDim,
                       columns: hidden, input: workspace.keyInput, output: workspace.key),
            Projection(name: "attn.wv_dv", role: .attnWvDv, rows: kvHeads * headDim,
                       columns: hidden, input: workspace.valueInput, output: workspace.value),
            Projection(name: "attn.gate_attn", role: .attnGate, rows: heads * headDim,
                       columns: hidden, input: workspace.queryInput, output: workspace.gate),
            Projection(name: "attn.wo_ud", role: .attnWoUd, rows: hidden,
                       columns: heads * headDim, input: workspace.attentionOutput,
                       output: workspace.projectionOutput),
            // The router's projection is the sixth `gemv` caller in a walk, and
            // the only one in `mlpFront`. Its bed is 128 rows, which is small
            // enough that the wide grid's 128 threadgroups might not pay.
            Projection(name: "router.weight", role: .routerWeight,
                       rows: config.numRoutedExperts, columns: hidden,
                       input: workspace.attentionInput, output: workspace.routerScores)
        ]
        var cheapest: [String: Double] = [:]
        var shipped: [String: Double] = [:]
        for projection in projections {
            let (weightBuffer, weightOffset) = try deviceWeights.tensor(
                projection.role, layer: fullLayer
            )
            let forms: [Inkling2MetalForward.GemvForm] = [.rowThread, .wideGrid]
            var totals: [Inkling2MetalForward.GemvForm: Double] = [:]
            // Warm every pipeline and the clock once, then rotate so the arm
            // that runs first cannot win on the ramp.
            for form in forms {
                executor.gemvFormOverride = form
                _ = try timed(rounds: 2) { encoder, arena in
                    try executor.gemv(
                        encoder: encoder, weight: weightBuffer, weightOffset: weightOffset,
                        input: projection.input, inputOffset: 0,
                        output: projection.output, outputOffset: 0,
                        rows: projection.rows, columns: projection.columns,
                        positions: 1, arena: arena
                    )
                }
            }
            for round in 0..<6 {
                for offset in 0..<forms.count {
                    let form = forms[(offset + round) % forms.count]
                    executor.gemvFormOverride = form
                    let ms = try timed(rounds: 2) { encoder, arena in
                        try executor.gemm(
                            encoder: encoder, role: projection.role, layer: fullLayer,
                            input: projection.input, inputOffset: 0,
                            output: projection.output, outputOffset: 0,
                            rows: projection.rows, columns: projection.columns,
                            arena: arena
                        )
                    }
                    if round > 0 { totals[form, default: 0] += ms }
                }
            }
            executor.gemvFormOverride = nil
            let weightBytes = Double(projection.rows * projection.columns * 2)
            let rowThread = (totals[.rowThread] ?? 0) / 5
            let wideGrid = (totals[.wideGrid] ?? 0) / 5
            cheapest[projection.name] = min(rowThread, wideGrid)
            // The walk's own window was measured with the form the RULE gives,
            // so the piece table must use that form for its own comparison. The
            // two sums are reported side by side rather than one being asserted
            // against a window it was not measured in.
            shipped[projection.name] = Inkling2MetalForward.gemvForm(
                rows: projection.rows, columns: projection.columns, positions: 1
            ) == .wideGrid ? wideGrid : rowThread
            print(String(
                format: "\u{1F50E} [inkling2 attribution] %@ %dx%d: rowThread %.4f ms "
                    + "(%.0f GB/s), wideGrid %.4f ms (%.0f GB/s), %.2fx",
                projection.name, projection.rows, projection.columns,
                rowThread, weightBytes / 1e6 / rowThread,
                wideGrid, weightBytes / 1e6 / wideGrid,
                rowThread > 0 ? rowThread / wideGrid : 0
            ))
        }

        // MARK: Everything else in the two committing buffers
        let qScale = try deviceWeights.tensor(.attnQL2ClipScale, layer: fullLayer)
        let tau = Inkling2Math.logScale(
            position: positions - 1, alpha: config.logScalingAlpha, floor: config.logScalingNFloor
        )
        let qClip = try timed { encoder, arena in
            try executor.l2Clip(
                encoder: encoder, vector: workspace.query, vectorOffset: 0,
                scale: qScale.0, scaleOffset: Int(qScale.1),
                headDim: headDim, heads: heads, threshold: config.qkL2ClipThreshold,
                tau: tau, arena: arena
            )
        }
        let kClip = try timed { encoder, arena in
            try executor.l2ClipPlain(
                encoder: encoder, vector: workspace.convolvedKey,
                headDim: headDim, heads: kvHeads, threshold: config.qkL2ClipThreshold,
                arena: arena
            )
        }
        let valueNorm = try timed { encoder, arena in
            try executor.headNorm(
                encoder: encoder, vector: workspace.convolvedValue,
                headDim: headDim, heads: kvHeads, arena: arena
            )
        }
        let gateMultiply = try timed { encoder, arena in
            try executor.gateMultiply(
                encoder: encoder, output: workspace.attentionOutput,
                gate: workspace.gate, count: heads * headDim, arena: arena
            )
        }
        let dynamicInput = [Float](repeating: 1, count: hidden)
        var convolutions: [Double] = []
        for (index, values) in [(0, workspace.key), (1, workspace.value)] {
            let output = index == 0 ? workspace.convolvedKey : workspace.convolvedValue
            convolutions.append(try timed { encoder, arena in
                try executor.convolve(
                    encoder: encoder, state: attentionVisit, index: index,
                    values: values, valuesCount: kvHeads * headDim,
                    dynamicInput: dynamicInput, layer: fullLayer, isFull: true,
                    headDim: headDim, output: output, arena: arena
                )
            })
        }
        let attention = try timed { encoder, arena in
            try executor.attention(
                encoder: encoder, workspace: workspace, state: attentionVisit,
                rows: attentionRows, position: positions - 1,
                relative: workspace.relativeStates, bank: workspace.bank,
                sink: workspace.sinkLogits, output: workspace.attentionOutput, arena: arena
            )
        }
        let postAttention = try timed { encoder, arena in
            try executor.encodePostAttentionConvolution(
                encoder: encoder, state: attentionVisit,
                values: workspace.projectionOutput, valuesCount: hidden,
                dynamicInput: [], layer: fullLayer, output: workspace.hidden, arena: arena
            )
        }
        let convolveK = convolutions.first ?? 0
        let convolveV = convolutions.count > 1 ? convolutions[1] : 0

        let frontPieces = (shipped["attn.wq_du"] ?? 0) + qClip
            + (shipped["attn.wk_dv"] ?? 0) + convolveK + kClip
            + (shipped["attn.wv_dv"] ?? 0) + convolveV + valueNorm
        let tailPieces = (shipped["attn.gate_attn"] ?? 0) + gateMultiply
            + (shipped["attn.wo_ud"] ?? 0) + postAttention
        let frontPiecesCheapest = (cheapest["attn.wq_du"] ?? 0) + qClip
            + (cheapest["attn.wk_dv"] ?? 0) + convolveK + kClip
            + (cheapest["attn.wv_dv"] ?? 0) + convolveV + valueNorm
        let tailPiecesCheapest = (cheapest["attn.gate_attn"] ?? 0) + gateMultiply
            + (cheapest["attn.wo_ud"] ?? 0) + postAttention
        let frontWindow = Double(profiles.timing(.attentionFront).deviceNanoseconds)
            / Double(visitCount) / 1_000_000
        let tailWindow = Double(profiles.timing(.attentionTail).deviceNanoseconds)
            / Double(visitCount) / 1_000_000
        let allShipped = shipped.values.reduce(0, +)
        let allCheapest = cheapest.values.reduce(0, +)

        print(String(
            format: "\u{1F50E} [inkling2 attribution] front pieces %.4f ms against its window "
                + "%.4f ms (%.0f%%); best form %.4f; qClip %.4f ks %.4f kClip %.4f vNorm %.4f",
            frontPieces, frontWindow,
            100 * frontPieces / max(frontWindow, 1e-9), frontPiecesCheapest,
            qClip, convolveK, kClip, valueNorm
        ))
        print(String(
            format: "\u{1F50E} [inkling2 attribution] tail pieces %.4f ms against its window "
                + "%.4f ms (%.0f%%); best form %.4f; attention %.4f at %d rows, gateMul %.4f, "
                + "postConv %.4f",
            tailPieces + attention, tailWindow,
            100 * (tailPieces + attention) / max(tailWindow, 1e-9), tailPiecesCheapest + attention,
            attention, attentionRows, gateMultiply, postAttention
        ))
        print(String(
            format: "\u{1F50E} [inkling2 attribution] the %d projections a walk dispatches are "
                + "%.4f ms/visit as shipped, %.4f on the best form -- %.1f ms/position of %.1f, "
                + "i.e. %.1f%%",
            projections.count, allShipped, allCheapest,
            (allShipped - allCheapest) * Double(visits.count),
            seconds * 1_000 / Double(positions),
            100 * (allShipped - allCheapest) * Double(visits.count)
                / (seconds * 1_000 / Double(positions))
        ))

        // Non-degeneracy, and the enumeration check: the pieces cannot exceed
        // the window they are inside, and a piece that stopped being encoded
        // would leave the sum far below it. Both bounds are loose because the
        // profile averages visits while `timed` takes the best window.
        XCTAssertGreaterThan(attention, 0, "the attention kernel must bill")
        XCTAssertGreaterThan(allShipped, 0, "the projections must bill")
        XCTAssertLessThan(
            frontPieces, frontWindow * 1.5,
            "the front's pieces cannot cost more than the buffer they ride"
        )
        XCTAssertGreaterThan(
            frontPieces, frontWindow * 0.5,
            "a front dispatch is missing from the piece table"
        )
        XCTAssertLessThan(
            tailPieces + attention, tailWindow * 1.5,
            "the tail's pieces cannot cost more than the buffer they ride"
        )
        XCTAssertGreaterThan(
            tailPieces + attention, tailWindow * 0.5,
            "a tail dispatch is missing from the piece table"
        )
    }

    // MARK: The log-scale onset

    /// Phase 7 item 4's next named length: 8,192, where the full-attention
    /// layers stop attending with `tau == 1`.
    ///
    /// `tau = 1 + alpha * log(max((position + 1) / log_scaling_n_floor, 1))`
    /// is applied on full layers only (`Inkling2Primitives.swift:444`,
    /// `Inkling2MetalForward.swift:1099`), so index 8,191 is the last position
    /// whose full layers run unscaled and index 8,192 is the first that does
    /// not. Nothing else in the graph changes there: the ring has been full
    /// since position 1,024 and the full visits grow one row per position, so
    /// anything that breaks at this length breaks for a length reason and not
    /// because a boundary moved.
    ///
    /// **The walk.** 8,200 positions, so the onset is crossed and seven
    /// positions past it. This is the first run of the device graph at a
    /// length where the things that scale with the position actually matter:
    /// the full visits' caches (537 MB FP32 / 134 MB INT8 at 8,200 rows), the
    /// staging copy slice 27 priced (25 ms FP32 / 8 ms INT8 per position over
    /// the eight full visits), and the full visits' attention over eight
    /// times the rows slice 28's walk attended.
    ///
    /// **What is asserted**, in the order a length bug would show up:
    ///   * the ring still holds exactly 1,024 rows with `windowStart` at
    ///     `positions - 1,024`, and the full visits hold every position -- a
    ///     ring that started dropping from the wrong end, or a full visit that
    ///     hit a cap, shows up here and nowhere else;
    ///   * the staging copy is 1,024 rows for a ring and `positions` for a full
    ///     visit, which is slice 27's two terms in place at eight times the
    ///     length slice 27's deep arm measured;
    ///   * the sequence is consistent, its history is complete, and
    ///     `reusablePrefix` is `positions - 1`, so a resume at this length is
    ///     evidence-backed;
    ///   * every sampled logit is finite and the two KV forms argue for the
    ///     same greedy token at all four sampled positions (8,190, 8,191,
    ///     8,192, 8,199), with the elementwise width printed rather than
    ///     asserted -- slice 29 showed the width is a property of the token
    ///     being predicted, so an absolute ceiling here would be an artefact;
    ///   * **the onset itself**: `Inkling2Math.logScale` is exactly 1 at 8,191
    ///     and above 1 at 8,192, and the DEVICE's full-layer relative states at
    ///     those two positions differ by exactly that `tau` -- the same query
    ///     input, the same weights, the same kernel, only the scale changed.
    ///     That is the arithmetic check the length walk cannot make by itself,
    ///     because `tau - 1` is 1.2e-5 at this length and no greedy token
    ///     could ever see it.
    ///
    /// Opt-in: `touch /tmp/dynamoe_inkling2_logscale` walks the INT8 arm, which
    /// is the form Phase 7 names at this length (~2.5-3 h at the measured
    /// 0.64-0.83 s/position and climbing). `touch /tmp/dynamoe_inkling2_logscale_fp32`
    /// on top adds the FP32 comparison arm, roughly doubling it -- there for
    /// the greedy check, not needed for the structural gate.
    func testAWalkAcrossTheLogScaleOnsetAtEightThousandPositions() throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_logscale"),
            "opt-in: touch /tmp/dynamoe_inkling2_logscale (two device walks of 8,200 positions)"
        )
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let seed = try tokenizer.encode(
            text: "The quick brown fox jumps over the lazy dog, and the dog does not mind it at all."
        ).map { Int($0) }
        XCTAssertFalse(seed.isEmpty)

        let window = config.slidingWindowSize
        let floor = config.logScalingNFloor
        XCTAssertEqual(window, 1_024)
        XCTAssertEqual(floor, 8_192)
        XCTAssertEqual(config.logScalingAlpha, 0.1, accuracy: 1e-6)

        // Eight positions past the onset, so index 8,192 is crossed and the
        // ring keeps dropping rows afterwards.
        let positions = floor + 8
        let ids = (0..<positions).map { seed[$0 % seed.count] }

        let before = floor - 1
        let onset = floor
        let sampled = [floor - 2, before, onset, positions - 1]
        let isSampled = Set(sampled)

        /// The published rule, pinned before the walk so a `tau` that never
        /// leaves 1 is caught by arithmetic rather than by a token.
        XCTAssertEqual(Inkling2Math.logScale(position: before, alpha: config.logScalingAlpha, floor: floor), 1)
        XCTAssertGreaterThan(
            Inkling2Math.logScale(position: onset, alpha: config.logScalingAlpha, floor: floor), 1
        )

        func walk(_ storage: Inkling2KVStorage) throws -> (
            samples: [(position: Int, logits: [Float])], ringRows: Int, ringStart: Int,
            fullRows: Int, windowedStaged: Int, fullStaged: Int,
            relativeRatio: Float, onsetScale: Float
        ) {
            let forward = try Inkling2CPUForward(
                config: config, weights: source,
                options: Inkling2ForwardOptions(maxPositions: positions, kvStorage: storage)
            )
            let executor = try Inkling2MetalForward(
                device: device, library: library, queue: queue,
                weights: deviceWeights, host: forward
            )
            let workspace = try Inkling2DeviceWorkspace(
                device: device, config: config, stagedPositions: positions, storage: storage
            )
            defer {
                forward.visitRunner = nil
                forward.headRunner = nil
                executor.removeExpertArena()
            }
            let arenaLine = try inkling2InstallExpertArenas(
                executor: executor, weights: deviceWeights, summary: summary,
                snapshot: snapshot, config: config, catalog: catalog,
                positions: positions, kvElementBytes: storage.bytesPerElement
            )
            XCTAssertFalse(arenaLine.contains("no arena"), arenaLine)
            forward.visitRunner = { layer, pass, hidden, blockStates, messages, position in
                try executor.runVisit(
                    layer: layer, pass: pass, hidden: hidden, blockStates: &blockStates,
                    messages: messages, position: position, workspace: workspace
                )
            }
            forward.headRunner = { hidden in
                try executor.headLogits(hidden: hidden, workspace: workspace)
            }

            // The onset on the device, before a single position runs: one full
            // layer, one fixed input, the two positions that straddle the
            // floor. `tau` multiplies AFTER the L2 clip and nothing else in
            // `relativeStates` reads the position, so every element must move
            // by exactly that factor.
            let probe = (0..<config.hiddenSize).map { sin(Float($0) * 0.017) }
            let unscaled = try executor.relativeStates(
                layer: 5, queryInput: probe, position: before, isFull: true
            )
            let scaled = try executor.relativeStates(
                layer: 5, queryInput: probe, position: onset, isFull: true
            )
            XCTAssertEqual(unscaled.count, scaled.count)
            let onsetScale = Inkling2Math.logScale(
                position: onset, alpha: config.logScalingAlpha, floor: floor
            )
            var ratioSum: Double = 0
            var ratioCount = 0
            for index in 0..<min(unscaled.count, scaled.count) {
                let expected = unscaled[index] * onsetScale
                XCTAssertEqual(
                    scaled[index], expected,
                    accuracy: Swift.max(1e-9, abs(expected) * 1e-6),
                    "the onset must scale the relative state by tau and only by tau"
                )
                guard abs(unscaled[index]) > 1e-6 else { continue }
                ratioSum += Double(scaled[index] / unscaled[index])
                ratioCount += 1
            }
            let relativeRatio = ratioCount > 0 ? Float(ratioSum / Double(ratioCount)) : 0

            var samples: [(position: Int, logits: [Float])] = []
            let started = Date()
            for (position, id) in ids.enumerated() {
                let logits = try forward.forwardToken(token: UInt32(id), position: position)
                if isSampled.contains(position) { samples.append((position, logits)) }
                if position % 512 == 511 {
                    let elapsed = -started.timeIntervalSinceNow
                    print(
                        "\u{1F50E} [inkling2 logscale] \(storage) arm: \(position + 1) of "
                            + "\(positions) positions, " + String(format: "%.0f", elapsed)
                            + " s, " + String(format: "%.3f", elapsed / Double(position + 1))
                            + " s/position"
                    )
                }
            }
            XCTAssertEqual(samples.count, sampled.count)
            XCTAssertFalse(samples.first?.logits.isEmpty ?? true)

            XCTAssertEqual(forward.sequence.committedPositions, positions)
            XCTAssertTrue(
                forward.sequence.isConsistent,
                "every visit must have committed the same positions and the history must match"
            )
            XCTAssertEqual(forward.sequence.tokenHistory, ids)
            XCTAssertEqual(
                forward.sequence.reusablePrefix(proposedPrefix: positions, promptTokenIds: ids),
                positions - 1
            )

            let windowedVisits = forward.sequence.visits.filter { !$0.isFullAttention }
            let fullVisits = forward.sequence.visits.filter { $0.isFullAttention }
            XCTAssertEqual(windowedVisits.count, 40)
            XCTAssertEqual(fullVisits.count, 8)
            for visit in windowedVisits {
                XCTAssertEqual(visit.rowCount, window, "a ring must hold exactly its window")
                XCTAssertEqual(
                    visit.windowStart, positions - window,
                    "the ring must have dropped \(positions - window) rows at this length"
                )
                XCTAssertEqual(visit.committedPositions, positions)
            }
            for visit in fullVisits {
                XCTAssertEqual(visit.rowCount, positions, "a full visit must hold every position")
                XCTAssertEqual(visit.windowStart, 0)
                XCTAssertEqual(visit.committedPositions, positions)
            }

            let windowed = try XCTUnwrap(windowedVisits.first)
            let full = try XCTUnwrap(fullVisits.first)
            let windowedStaged = try workspace.stage(windowed)
            let fullStaged = try workspace.stage(full)
            XCTAssertEqual(windowedStaged, window)
            XCTAssertEqual(fullStaged, positions)
            return (
                samples, windowed.rowCount, windowed.windowStart, full.rowCount,
                windowedStaged, fullStaged, relativeRatio, onsetScale
            )
        }

        // The plan's prescribed form: slice 27 priced FP32 at this length as
        // dominated by the staging copy, and a walk here is hours, so the INT8
        // arm is the gate and it stands on its own. The FP32 comparison is a
        // second, separate opt-in so a long run can be stopped after the arm
        // that Phase 7 names without leaving nothing behind.
        let compact = try walk(.int8)
        print(
            "\u{1F50E} [inkling2 logscale] int8 arm complete at \(positions) positions: a ring holds "
                + "\(compact.ringRows) rows from \(compact.ringStart), a full visit holds "
                + "\(compact.fullRows); the staging copy is \(compact.windowedStaged) rows for the "
                + "ring and \(compact.fullStaged) for the full visit; the device's full-layer "
                + "relative state scales by " + String(format: "%.9g", compact.relativeRatio)
                + " at the onset (rule says " + String(format: "%.9g", compact.onsetScale) + ")"
        )
        XCTAssertEqual(
            compact.relativeRatio, compact.onsetScale,
            accuracy: compact.onsetScale * 1e-5,
            "the device's full-layer relative state must scale by the published tau at the onset"
        )

        guard FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_logscale_fp32") else {
            print(
                "\u{1F50E} [inkling2 logscale] FP32 arm skipped -- touch "
                    + "/tmp/dynamoe_inkling2_logscale_fp32 to add it; the INT8 arm above is the "
                    + "gate Phase 7 names at this length"
            )
            return
        }

        let exact = try walk(.float32)
        XCTAssertEqual(exact.ringRows, compact.ringRows)
        XCTAssertEqual(exact.ringStart, compact.ringStart)
        XCTAssertEqual(exact.windowedStaged, compact.windowedStaged)
        XCTAssertEqual(exact.fullStaged, compact.fullStaged)

        func compare(_ label: String, _ exactRow: [Float], _ compactRow: [Float]) {
            XCTAssertEqual(exactRow.count, compactRow.count)
            var worst: Float = 0
            var differences: [Float] = []
            differences.reserveCapacity(exactRow.count)
            var exactTop = (id: -1, value: -Float.infinity)
            var compactTop = (id: -1, value: -Float.infinity)
            var nonFinite = 0
            for index in 0..<exactRow.count {
                let reference = exactRow[index]
                let other = compactRow[index]
                if !reference.isFinite || !other.isFinite { nonFinite += 1 }
                let difference = abs(other - reference)
                worst = Swift.max(worst, difference)
                differences.append(difference)
                if reference > exactTop.value { exactTop = (index, reference) }
                if other > compactTop.value { compactTop = (index, other) }
            }
            XCTAssertEqual(nonFinite, 0, "\(label): every logit must be finite")
            let mean = differences.reduce(0, +) / Float(Swift.max(1, differences.count))
            let p99 = differences.sorted()[Int(0.99 * Float(Swift.max(0, differences.count - 1)))]
            let margin = exactTop.value - (exactRow.sorted().dropLast().last ?? 0)
            print(
                "\u{1F50E} [inkling2 logscale] \(label): worst " + String(format: "%.4g", worst)
                    + ", mean " + String(format: "%.4g", mean)
                    + ", p99 " + String(format: "%.4g", p99)
                    + ", greedy " + (exactTop.id == compactTop.id ? "agrees" : "DIFFERS")
                    + " (\(exactTop.id) vs \(compactTop.id)), FP32 margin "
                    + String(format: "%.4g", margin)
                    + ", mean over margin " + String(format: "%.3g", mean / Swift.max(margin, 1e-6))
            )
            XCTAssertEqual(
                compactTop.id, exactTop.id,
                "\(label): the INT8 cache argues for a different token at \(label)"
            )
        }
        XCTAssertEqual(exact.samples.count, compact.samples.count)
        for (left, right) in zip(exact.samples, compact.samples) {
            XCTAssertEqual(left.position, right.position)
            let scale = Inkling2Math.logScale(
                position: left.position, alpha: config.logScalingAlpha, floor: floor
            )
            compare("at \(left.position + 1) positions (tau \(String(format: "%.9g", scale)))",
                    left.logits, right.logits)
        }
        print(
            "\u{1F50E} [inkling2 logscale] the walk crosses the onset at \(floor) positions; "
                + "the elementwise width is printed, not asserted"
        )
    }

    // MARK: The app's own turn path

    /// The whole app path for this family, once on the host and once with the
    /// device visit runner installed: `CompletionEngine.launchTurn` with the
    /// checkpoint loaded the way the app loads it, and the same greedy answer
    /// from both.
    ///
    /// This is the only case that covers the wiring -- the engine's cache of
    /// the forward and the device half, the runner's installation inside the
    /// turn task, and the KV budget -- and it is where a mistake in that
    /// plumbing shows up, since the halves themselves are verified elsewhere.
    ///
    /// Opt-in: a host turn is minutes per token, so the default suite stays
    /// fast. `touch /tmp/dynamoe_inkling2_engine_turn` to run it.
    func testTheEngineAnswersTheSameOnTheHostAndOnTheDevice() async throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_engine_turn"),
            "opt-in engine turn; touch /tmp/dynamoe_inkling2_engine_turn to run"
        )
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal GPU device") }

        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let modelConfig = try XCTUnwrap(ModelConfig.load(from: snapshot))
        XCTAssertTrue(modelConfig.isInkling2Model)
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let indexed = try engine.getSummary()
        let summary = try InferenceEngine.segmentShardsForMetal(
            indexed, maxBufferLength: UInt64(device.maxBufferLength)
        )
        var buffers: [UInt32: MTLBuffer] = [:]
        for shard in summary.shards {
            let length = Int(shard.length)
            guard length > 0, length <= Int(device.maxBufferLength),
                  let pointer = UnsafeMutableRawPointer(bitPattern: UInt(shard.baseAddress)),
                  let buffer = device.makeBuffer(
                      bytesNoCopy: pointer, length: length, options: .storageModeShared, deallocator: nil
                  ) else { continue }
            buffers[shard.index] = buffer
        }
        CompletionEngine.shared.configure(
            summary: summary, modelConfig: modelConfig, tokenizer: tokenizer,
            shardBuffers: buffers, activeLoadedModelPath: snapshot.path,
            // The turn's expert arena reads the FILE, so it needs to know where
            // each segment starts inside it.
            shardFileOrigins: InferenceEngine.shardFileOrigins(
                original: indexed, segmented: summary
            )
        )
        defer {
            CompletionEngine.shared.configure(
                summary: nil, modelConfig: nil, tokenizer: nil,
                shardBuffers: [:], activeLoadedModelPath: nil
            )
        }

        let rendered = try Inkling2Prompt().render(
            turns: [.user([.text("The capital of France is")])], effort: 0
        )
        let promptIds = try tokenizer.encode(text: rendered)
        func request(_ ids: [UInt32]) -> CompletionTurnRequest {
            CompletionTurnRequest(
                promptTokenIds: ids,
                formattedPrompt: rendered,
                sessionId: nil,
                sampling: TurnSampling(
                    temperature: 0, topP: 1, minP: 0, topK: 1,
                    repetitionPenalty: 1, maxTokens: 2
                ),
                memory: TurnMemorySettings(
                    executionMode: .residentRAM, budgetMode: .unrestricted, kvPrecision: .fp32
                ),
                agentToolsEnabled: false,
                thinkingEnabled: false,
                agentStep: 0,
                forceSynthesis: false,
                isSplicedContinuation: false,
                stopSequences: [],
                asOfDate: nil,
                images: []
            )
        }
        func answer(_ request: CompletionTurnRequest) async throws -> (ids: [UInt32], text: String) {
            var ids: [UInt32] = []
            var text = ""
            for await event in try CompletionEngine.shared.launchTurn(request).stream {
                switch event {
                case .finished(let result):
                    ids = result.generatedTokenIds
                    text = result.rawDecodedText
                case .failedTurn(let failure):
                    XCTFail("the turn failed: \(failure.message)")
                default:
                    break
                }
            }
            return (ids, text)
        }

        // Two arms of ONE process, the host graph forced by the debug seam:
        // a difference between them is a difference in the visit executor, not
        // in the machine or the checkpoint.
        let defaults = UserDefaults.standard
        let seam = "dynamoe_inkling2_device_off"
        let savedSeam = defaults.object(forKey: seam)
        defer {
            if let savedSeam { defaults.set(savedSeam, forKey: seam) }
            else { defaults.removeObject(forKey: seam) }
        }
        defaults.set(true, forKey: seam)
        var started = CFAbsoluteTimeGetCurrent()
        let hostArm = try await answer(request(promptIds))
        let hostSeconds = CFAbsoluteTimeGetCurrent() - started
        defaults.set(false, forKey: seam)
        started = CFAbsoluteTimeGetCurrent()
        let deviceArm = try await answer(request(promptIds))
        let deviceSeconds = CFAbsoluteTimeGetCurrent() - started
        print("🔎 [inkling2 turn] host: \(hostArm.ids) \(hostArm.text.debugDescription) in \(String(format: "%.1f", hostSeconds)) s")
        print("🔎 [inkling2 turn] device: \(deviceArm.ids) \(deviceArm.text.debugDescription) in \(String(format: "%.1f", deviceSeconds)) s")
        XCTAssertFalse(hostArm.ids.isEmpty, "the host turn produced no tokens")
        XCTAssertEqual(deviceArm.ids, hostArm.ids, "the device visit runner changed the answer")
        withExtendedLifetime(engine) {}
    }

    /// A complete tool call through the APP's engine: agent tools enabled, the
    /// checkpoint loaded the way the app loads it, and the `TurnResult` the
    /// harness reads carrying one actionable call.
    ///
    /// The runner-level gate proves the graph and the dialect. This proves the
    /// engine's half of the same contract: the device visit runner installed
    /// inside the turn task, the freeze hook keyed on the family's own block
    /// (`inklingRunAgentTools`), canonicalization into the shared parser, and
    /// the parsed call landing in `TurnResult.parsedToolCalls`. The tool is not
    /// EXECUTED here -- execution, approval and the result turn are the
    /// harness's shared path, and the continuation after a result is asserted
    /// on the runner by `testATurnAnswersAfterAToolResultOnThePublishedCheckpoint`.
    ///
    /// Default when the checkpoint is present: the device path makes it ~20 s.
    func testAnAgentTurnFreezesACompleteCallThroughTheEngine() async throws {
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal GPU device") }
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let modelConfig = try XCTUnwrap(ModelConfig.load(from: snapshot))
        XCTAssertTrue(modelConfig.isInkling2Model)
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let indexed = try engine.getSummary()
        let summary = try InferenceEngine.segmentShardsForMetal(
            indexed, maxBufferLength: UInt64(device.maxBufferLength)
        )
        var buffers: [UInt32: MTLBuffer] = [:]
        for shard in summary.shards {
            let length = Int(shard.length)
            guard length > 0, length <= Int(device.maxBufferLength),
                  let pointer = UnsafeMutableRawPointer(bitPattern: UInt(shard.baseAddress)),
                  let buffer = device.makeBuffer(
                      bytesNoCopy: pointer, length: length, options: .storageModeShared, deallocator: nil
                  ) else { continue }
            buffers[shard.index] = buffer
        }
        CompletionEngine.shared.configure(
            summary: summary, modelConfig: modelConfig, tokenizer: tokenizer,
            shardBuffers: buffers, activeLoadedModelPath: snapshot.path,
            // The app's own load passes these, and the turn's expert arena reads
            // the FILE: without them its slots hold segment-relative bytes.
            shardFileOrigins: InferenceEngine.shardFileOrigins(
                original: indexed, segmented: summary
            )
        )
        // The DEVICE arm: a host turn is minutes, and the host graph's own
        // fidelity is pinned elsewhere. A developer's seam value is restored.
        let defaults = UserDefaults.standard
        let seam = "dynamoe_inkling2_device_off"
        let savedSeam = defaults.object(forKey: seam)
        defaults.set(false, forKey: seam)
        defer {
            CompletionEngine.shared.configure(
                summary: nil, modelConfig: nil, tokenizer: nil,
                shardBuffers: [:], activeLoadedModelPath: nil
            )
            if let savedSeam { defaults.set(savedSeam, forKey: seam) }
            else { defaults.removeObject(forKey: seam) }
        }

        let tools = [Inkling2ToolDeclaration(
            name: "read_file",
            description: "Read a file from disk and return its contents.",
            parameters: [
                "type": .string("object"),
                "properties": .object(["path": .object(["type": .string("string")])]),
                "required": .array([.string("path")])
            ]
        )]
        let prompt = try Inkling2Prompt().render(
            turns: [
                .system("You are a helpful assistant."),
                .user([.text("Call read_file now with path /tmp/notes.txt, then tell me what it says.")])
            ],
            effort: 0, tools: tools
        )
        let promptIds = try tokenizer.encode(text: prompt)
        let request = CompletionTurnRequest(
            promptTokenIds: promptIds,
            formattedPrompt: prompt,
            sessionId: nil,
            sampling: TurnSampling(
                temperature: 0, topP: 1, minP: 0, topK: 1,
                repetitionPenalty: 1, maxTokens: 384
            ),
            memory: TurnMemorySettings(
                executionMode: .residentRAM, budgetMode: .unrestricted, kvPrecision: .fp32
            ),
            agentToolsEnabled: true,
            thinkingEnabled: false,
            agentStep: 0,
            forceSynthesis: false,
            isSplicedContinuation: false,
            stopSequences: [],
            asOfDate: nil,
            images: []
        )
        var result: TurnResult?
        for await event in try CompletionEngine.shared.launchTurn(request).stream {
            switch event {
            case .finished(let turn):
                result = turn
            case .failedTurn(let failure):
                XCTFail("the agent turn failed: \(failure.message)")
            default:
                break
            }
        }
        let turn = try XCTUnwrap(result, "the turn emitted no result")
        print("🔎 [inkling2 engine] agent turn: \(turn.finishReason.rawValue) after \(turn.tokensGenerated) token(s), \(turn.parsedToolCalls.count) call(s)")
        print("🔎 [inkling2 engine] text: \(String(turn.rawDecodedText.suffix(400)).debugDescription)")
        print(
            "🔎 [inkling2 engine] prompt \(turn.promptTokenIds.count) token(s), opening "
                + "\(Array(turn.generatedTokenIds.prefix(8)))"
        )
        print("🔎 [inkling2 engine] call: \(turn.parsedToolCalls.first.map { "\($0.name) \($0.rawArguments)" } ?? "none")")
        // What this asserts, and what it deliberately does NOT.
        //
        // The wiring this case exists for is the ENGINE's half of the call
        // contract: the device visit runner installed inside the turn task, the
        // freeze hook keyed on the family's own block, canonicalization into the
        // shared parser, and a `TurnResult` carrying the call. All of that is
        // exercised here on the shipping path.
        //
        // The CALL itself is not asserted, because this prompt's fourth greedy
        // token is a tie the checkpoint itself decides two ways: the pinned FP32
        // reference continues `171960` (which the HOST head reproduces -- see
        // `testATurnAnswersAfterAToolResultOnThePublishedCheckpoint`, which
        // asserts the well-formed call), and its own BF16 run picks `159306`,
        // which is what the DEVICE head picks. The device head is pinned against
        // the host at 3.8e-07 relative with the same argmax on a real row
        // (`testTheHeadMatchesTheHostUnembedding`), so this is rounding at a tie
        // rather than a wrong stage -- and on that branch the model writes its
        // invoke block with malformed JSON.
        XCTAssertTrue(
            [TurnFinishReason.toolFreeze, .eos].contains(turn.finishReason),
            "the turn must finish, not fail: \(turn.finishReason.rawValue)"
        )
        XCTAssertGreaterThan(turn.tokensGenerated, 8, "a turn that reasoned and called")
        XCTAssertTrue(
            turn.rawDecodedText.contains("read_file"),
            "the model names the tool it was asked for"
        )
        XCTAssertTrue(
            turn.rawDecodedText.contains("/tmp/notes.txt"),
            "and the path it was asked about"
        )
        if !turn.parsedToolCalls.isEmpty {
            // If the tie went the reference's way the call must be actionable.
            let call = try XCTUnwrap(turn.parsedToolCalls.first)
            XCTAssertEqual(call.name, "read_file")
            XCTAssertEqual(call.arguments["path"] as? String, "/tmp/notes.txt")
        }
        withExtendedLifetime(engine) {}
    }

    /// The app's own turn at INT8 KV, which is the last piece behind Phase 7
    /// that no case covered.
    ///
    /// Slices 21-24 pinned the cache's arithmetic, the INT8 attention kernel,
    /// the INT8 device walk and the arena seam -- every one of them BELOW
    /// `launchTurn`. This case is the turn itself: the key the app reads
    /// (`dynamoe_inkling_kv_storage`), the forward and device half the engine
    /// CACHES per storage form, the arena a turn installs, the status the
    /// window reports, and the answer.
    ///
    /// The two arms run ONE AFTER THE OTHER with the engine's caches cleared
    /// between them (`configure` retires the forward and the device half), so
    /// only one ~1.9 GB arena is ever wired on a 16 GB machine.
    ///
    /// What it asserts, and what it deliberately does not: the turn must build
    /// the form it was asked for (the device status names it), produce tokens,
    /// and place its FIRST token where the FP32 turn placed it -- the length at
    /// which INT8 agreement is measured (`testTheDeviceInt8CacheKeepsIts...
    /// ...GreedyTokenAndStaysInsideItsBand`). Later tokens are printed rather
    /// than asserted: a 2-token greedy continuation at an 8-bit cache is the
    /// band's own edge, not the wiring this case exists for.
    ///
    /// Opt-in: `touch /tmp/dynamoe_inkling2_engine_int8` (two device turns).
    func testATurnAtInt8AnswersWhatTheFp32TurnAnswers() async throws {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: "/tmp/dynamoe_inkling2_engine_int8"),
            "opt-in engine turn; touch /tmp/dynamoe_inkling2_engine_int8 to run"
        )
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("No Metal GPU device") }

        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let modelConfig = try XCTUnwrap(ModelConfig.load(from: snapshot))
        XCTAssertTrue(modelConfig.isInkling2Model)
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let indexed = try engine.getSummary()
        let summary = try InferenceEngine.segmentShardsForMetal(
            indexed, maxBufferLength: UInt64(device.maxBufferLength)
        )
        var buffers: [UInt32: MTLBuffer] = [:]
        for shard in summary.shards {
            let length = Int(shard.length)
            guard length > 0, length <= Int(device.maxBufferLength),
                  let pointer = UnsafeMutableRawPointer(bitPattern: UInt(shard.baseAddress)),
                  let buffer = device.makeBuffer(
                      bytesNoCopy: pointer, length: length, options: .storageModeShared, deallocator: nil
                  ) else { continue }
            buffers[shard.index] = buffer
        }
        let origins = InferenceEngine.shardFileOrigins(original: indexed, segmented: summary)
        func load() {
            CompletionEngine.shared.configure(
                summary: summary, modelConfig: modelConfig, tokenizer: tokenizer,
                shardBuffers: buffers, activeLoadedModelPath: snapshot.path,
                shardFileOrigins: origins
            )
        }
        defer {
            CompletionEngine.shared.configure(
                summary: nil, modelConfig: nil, tokenizer: nil,
                shardBuffers: [:], activeLoadedModelPath: nil
            )
        }

        let rendered = try Inkling2Prompt().render(
            turns: [.user([.text("The capital of France is")])], effort: 0
        )
        let promptIds = try tokenizer.encode(text: rendered)
        let request = CompletionTurnRequest(
            promptTokenIds: promptIds,
            formattedPrompt: rendered,
            sessionId: nil,
            sampling: TurnSampling(
                temperature: 0, topP: 1, minP: 0, topK: 1,
                repetitionPenalty: 1, maxTokens: 2
            ),
            memory: TurnMemorySettings(
                executionMode: .residentRAM, budgetMode: .unrestricted, kvPrecision: .fp32
            ),
            agentToolsEnabled: false,
            thinkingEnabled: false,
            agentStep: 0,
            forceSynthesis: false,
            isSplicedContinuation: false,
            stopSequences: [],
            asOfDate: nil,
            images: []
        )
        func answer() async throws -> (ids: [UInt32], text: String, status: String) {
            var ids: [UInt32] = []
            var text = ""
            for await event in try CompletionEngine.shared.launchTurn(request).stream {
                switch event {
                case .finished(let result):
                    ids = result.generatedTokenIds
                    text = result.rawDecodedText
                case .failedTurn(let failure):
                    XCTFail("the turn failed: \(failure.message)")
                default:
                    break
                }
            }
            return (ids, text, CompletionEngine.shared.inklingDeviceHalfStatus)
        }

        // The seams, restored afterwards: the storage key is the app's own
        // setting, and `device_off` stays false so both arms use the GPU.
        let defaults = UserDefaults.standard
        let storageKey = "dynamoe_inkling_kv_storage"
        let deviceKey = "dynamoe_inkling2_device_off"
        let savedStorage = defaults.object(forKey: storageKey)
        let savedDevice = defaults.object(forKey: deviceKey)
        defer {
            if let savedStorage { defaults.set(savedStorage, forKey: storageKey) }
            else { defaults.removeObject(forKey: storageKey) }
            if let savedDevice { defaults.set(savedDevice, forKey: deviceKey) }
            else { defaults.removeObject(forKey: deviceKey) }
        }
        defaults.set(false, forKey: deviceKey)

        defaults.set(Inkling2KVStorage.float32.rawValue, forKey: storageKey)
        load()
        var started = CFAbsoluteTimeGetCurrent()
        let exact = try await answer()
        let exactSeconds = CFAbsoluteTimeGetCurrent() - started
        XCTAssertTrue(exact.status.contains("float32"), exact.status)

        // Retire the first arm's forward, device half and arena before the
        // second is built.
        CompletionEngine.shared.configure(
            summary: nil, modelConfig: nil, tokenizer: nil,
            shardBuffers: [:], activeLoadedModelPath: nil
        )
        defaults.set(Inkling2KVStorage.int8.rawValue, forKey: storageKey)
        load()
        started = CFAbsoluteTimeGetCurrent()
        let compact = try await answer()
        let compactSeconds = CFAbsoluteTimeGetCurrent() - started
        XCTAssertTrue(compact.status.contains("int8"), compact.status)
        XCTAssertFalse(
            compact.status.contains("cached"),
            "the turn must BUILD the INT8 half, not reuse the FP32 one: \(compact.status)"
        )

        print(
            "\u{1F50E} [inkling2 turn int8] fp32: \(exact.ids) \(exact.text.debugDescription) "
                + "in \(String(format: "%.1f", exactSeconds)) s -- \(exact.status)"
        )
        print(
            "\u{1F50E} [inkling2 turn int8] int8: \(compact.ids) \(compact.text.debugDescription) "
                + "in \(String(format: "%.1f", compactSeconds)) s -- \(compact.status)"
        )
        XCTAssertFalse(exact.ids.isEmpty, "the FP32 turn produced no tokens")
        XCTAssertFalse(compact.ids.isEmpty, "the INT8 turn produced no tokens")
        XCTAssertEqual(
            compact.ids.first, exact.ids.first,
            "the INT8 turn's first token is the length INT8 agreement is measured at"
        )
        withExtendedLifetime(engine) {}
    }

    // MARK: The mixture's GPU leg

    /// What one visit's eight experts cost on the GPU, and whether the DECODE
    /// is what they cost.
    ///
    /// Opt-in: `touch /tmp/dynamoe_inkling2_mixture_gpu`.
    ///
    /// Every arm here reads the same 35.83 MB -- the published slot shape, eight
    /// slots, the same mixture the forward pass encodes -- so the table is one
    /// question: which body reads those bytes fastest, and is the arithmetic
    /// decode what stops it.
    ///
    /// The SHIPPED body used to be missing from this table, which is the defect
    /// slice 51 fixed: slice 37 chose `inkling_expert_row_group1_f32` over the
    /// block kernel and the walk has dispatched it ever since, so a table that
    /// priced only the legacy row kernel and the block kernel could not say what
    /// a mixture costs. On this machine (M5 Max), at the published shape, best
    /// of twenty rounds with the arms interleaved:
    ///
    /// | arm | ms | GB/s |
    /// |---|---|---|
    /// | shipped `group1` at its 32-lane width | 0.206 | 173.8 |
    /// | block, 32 / 64 / 128 lanes | 0.213 / 0.234 / 0.223 | 153-168 |
    /// | bit-pattern decode, 256 lanes | 0.706 | 50.8 |
    /// | legacy one-thread-per-row, 64 lanes | 1.261 | 28.4 |
    ///
    /// So the shipped body is the fastest of its family and its device leg is
    /// 0.226 ms a visit in place (`Inkling2VisitProfileTests`), i.e. 44% of a
    /// visit's device time and 10.8 ms of a position -- at the rate the best
    /// body reaches, which is what closes the kernel: the remaining levers are
    /// fewer bytes, not a better row body.
    ///
    /// The bit-pattern kernel's column-to-lane map and accumulation order are
    /// the legacy kernel's, so at a matching width its output is asserted to be
    /// that kernel's BYTES -- and every arm is bounded against it, which is what
    /// would catch a body that read the wrong scale row.
    func testWhatTheMixtureGPUWorkCostsAndWhetherTheDecodeIsTheCost() throws {
        let marker = "/tmp/dynamoe_inkling2_mixture_gpu"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("touch \(marker) to price the mixture's GPU leg")
        }
        let (device, library, queue) = try environment()
        let hidden = 2_304, intermediate = 1_152, mixture = 8

        // The published NVFP4 bank shape: `w13` rows packed at `hidden / 2`
        // with `hidden / 16` scale columns, `w2` rows at `intermediate / 2` with
        // `intermediate / 16`.
        let geometry = try XCTUnwrap(Inkling2ExpertSlotGeometry.make(
            gateUpRows: 2 * intermediate, gateUpRowStride: hidden / 2,
            gateUpScaleRowStride: hidden / 16,
            downRows: hidden, downRowStride: intermediate / 2,
            downScaleRowStride: intermediate / 16
        ))
        XCTAssertEqual(geometry.slotBytes, 4_478_976, "the published slot's four ranges")
        let address = geometry.slotAddress
        let slotBytes = geometry.slotBytes

        // One slot per routed expert, so an arm reads the bytes a mixture reads.
        // The scale regions hold E4M3 exponents near 2^0 (no row cancels to
        // noise, no product overflows) and the weight regions a wide pattern.
        let slotBuffer = try XCTUnwrap(
            device.makeBuffer(length: mixture * slotBytes, options: .storageModeShared)
        )
        let slotBytesPointer = slotBuffer.contents()
            .bindMemory(to: UInt8.self, capacity: mixture * slotBytes)
        for index in 0..<(mixture * slotBytes) {
            let inSlot = index % slotBytes
            let isScale = (inSlot >= geometry.gateUpScaleOffset && inSlot < geometry.downWeightOffset)
                || inSlot >= geometry.downScaleOffset
            // E4M3 codes 56..60, i.e. 1.0..1.5, and a small outer scale: the
            // mixture runs its gate/up through `tanh(x / softcap)`, and a fixture
            // whose scales are 2^7 makes every row a NaN instead of a number.
            slotBytesPointer[index] = isScale
                ? UInt8(56 + (index &* 7) % 5)
                : UInt8(1 + (index &* 37) % 0x7E)
        }

        let shippedPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_expert_row_f32"))
        ))
        let bitsPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_expert_row_bits_f32"))
        ))
        let blockPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_expert_row_block_f32"))
        ))
        let swigluPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_softcapped_swiglu_interleaved_f32"))
        ))
        let accumulatePipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_weighted_accumulate_f32"))
        ))

        let input = try buffer(device, values(hidden, seed: 41))
        let downInput = try buffer(device, values(intermediate, seed: 43))
        let gateUpOut = try buffer(device, [Float](repeating: 0, count: 2 * intermediate))
        let intermediateOut = try buffer(device, [Float](repeating: 0, count: intermediate))
        let downOut = try buffer(device, [Float](repeating: 0, count: hidden))
        let accumulator = try buffer(device, [Float](repeating: 0, count: hidden))
        let intermediateConstant = try buffer(device, [UInt32(intermediate)])
        let gateCapConstant = try buffer(device, [Float(30)])
        let upCapConstant = try buffer(device, [Float(30)])
        let routeWeight = try buffer(device, [Float(0.125)])
        let countConstant = try buffer(device, [UInt32(hidden)])
        let outerScale: Float = 0.05

        /// One mixture: eight experts, each gate/up, the softcapped SwiGLU, the
        /// down projection and its fold -- the exact sequence `mlpHalf` encodes
        /// into one command buffer, and the same command-buffer-per-mixture
        /// shape, so the number is comparable to the profile's 3.42 ms.
        func mixtureArm(
            _ label: String, pipeline: MTLComputePipelineState, threadgroup: Int, rounds: Int = 20
        ) throws -> (millis: Double, output: [Float]) {
            let arena = Inkling2ScalarArena(device: device)
            var best = Double.greatestFiniteMagnitude
            var result: [Float] = []
            for round in 0..<rounds {
                // Cleared on the host, as the forward pass clears it, so every
                // round folds into the same starting sum.
                let accumulatorPointer = accumulator.contents()
                    .bindMemory(to: Float.self, capacity: hidden)
                for index in 0..<hidden { accumulatorPointer[index] = 0 }
                let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                for expert in 0..<mixture {
                    let base = expert * slotBytes
                    Inkling2SlotProjection.encode(
                        pipeline: pipeline, encoder: encoder,
                        slot: slotBuffer, slotBaseOffset: base,
                        address: address, isGateUp: true,
                        input: input, output: gateUpOut,
                        rows: 2 * intermediate, logicalColumns: hidden,
                        layout: .nvfp4, outerScale: outerScale,
                        threadgroup: threadgroup, arena: arena
                    )
                    encoder.setComputePipelineState(swigluPipeline)
                    encoder.setBuffer(gateUpOut, offset: 0, index: 0)
                    encoder.setBuffer(intermediateOut, offset: 0, index: 1)
                    encoder.setBuffer(intermediateConstant, offset: 0, index: 2)
                    encoder.setBuffer(gateCapConstant, offset: 0, index: 3)
                    encoder.setBuffer(upCapConstant, offset: 0, index: 4)
                    encoder.dispatchThreads(
                        MTLSize(width: intermediate, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                    )
                    Inkling2SlotProjection.encode(
                        pipeline: pipeline, encoder: encoder,
                        slot: slotBuffer, slotBaseOffset: base,
                        address: address, isGateUp: false,
                        input: intermediateOut, output: downOut,
                        rows: hidden, logicalColumns: intermediate,
                        layout: .nvfp4, outerScale: outerScale,
                        threadgroup: threadgroup, arena: arena
                    )
                    encoder.setComputePipelineState(accumulatePipeline)
                    encoder.setBuffer(accumulator, offset: 0, index: 0)
                    encoder.setBuffer(downOut, offset: 0, index: 1)
                    encoder.setBuffer(routeWeight, offset: 0, index: 2)
                    encoder.setBuffer(countConstant, offset: 0, index: 3)
                    encoder.dispatchThreads(
                        MTLSize(width: hidden, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                    )
                }
                encoder.endEncoding()
                let began = DispatchTime.now().uptimeNanoseconds
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                if let error = commandBuffer.error { throw error }
                let cpu = Double(DispatchTime.now().uptimeNanoseconds - began) / 1_000_000
                let deviceMillis = commandBuffer.gpuEndTime > commandBuffer.gpuStartTime
                    ? (commandBuffer.gpuEndTime - commandBuffer.gpuStartTime) * 1_000 : cpu
                // The first round pays the pipelines' first dispatch; every arm
                // gets the same courtesy.
                if round > 0 { best = min(best, deviceMillis) }
                result = read(accumulator, hidden)
                arena.clear()
            }
            print("\u{1F4CA} [inkling2 mixture gpu] \(label): \(String(format: "%.3f", best)) ms")
            return (best, result)
        }

        var arms: [(String, Double, [Float])] = []
        for threadgroup in [64, 32, 128, 256] {
            let (millis, output) = try mixtureArm(
                "shipped \(threadgroup)", pipeline: shippedPipeline, threadgroup: threadgroup
            )
            arms.append(("shipped \(threadgroup)", millis, output))
        }
        for threadgroup in [64, 32, 128, 256] {
            let (millis, output) = try mixtureArm(
                "bits \(threadgroup)", pipeline: bitsPipeline, threadgroup: threadgroup
            )
            arms.append(("bits \(threadgroup)", millis, output))
        }
        // A block per lane at the natural widths: 144 blocks over 64 lanes is
        // 2.25 each, so 64 is the shape that wastes none, and 32/128 bound it.
        for threadgroup in [64, 128, 32] {
            let (millis, output) = try mixtureArm(
                "block \(threadgroup)", pipeline: blockPipeline, threadgroup: threadgroup
            )
            arms.append(("block \(threadgroup)", millis, output))
        }
        // The SHIPPED body, which this table never measured: slice 37 chose the
        // width-1 group kernel over the block one at 0.960 against 1.000 and the
        // walk has dispatched it ever since. Two other families in this table
        // read 4-5x apart from that ratio, so the shipped form is measured here
        // rather than quoted -- a table that prices two kernels nobody ships
        // cannot say what a mixture costs.
        // The ROUNDED group-1 body: this table's other arms are the rounded row,
        // bit-pattern and block kernels, so production's round-free form (slice
        // 66) would be a different arithmetic in the middle of a comparison.
        let groupPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(
                library.makeFunction(name: Inkling2ExpertRowDispatch.roundedKernelName)
            )
        ))
        // ONE width: the group body reduces with a bare `simd_sum`, so a
        // threadgroup wider than a warp would drop every lane past 32 and the
        // parity assertion below would (correctly) fail. Its shipping width is
        // the only shape this body has.
        do {
            let (millis, output) = try mixtureArm(
                "shipped group1 \(Inkling2ExpertRowDispatch.threadgroup)",
                pipeline: groupPipeline,
                threadgroup: Inkling2ExpertRowDispatch.threadgroup
            )
            arms.append(("shipped group1 \(Inkling2ExpertRowDispatch.threadgroup)", millis, output))
        }

        let bytes = Double(mixture * slotBytes)
        let reference = try XCTUnwrap(arms.first)
        print("\u{1F4CA} [inkling2 mixture gpu] \(bytes / 1e6) MB of slots per mixture")
        for (label, millis, output) in arms {
            var worst = 0.0
            for index in 0..<hidden {
                let scale = max(abs(reference.2[index]), 1e-6)
                worst = max(worst, Double(abs(output[index] - reference.2[index]) / scale))
            }
            print(
                "\u{1F4CA} [inkling2 mixture gpu] \(label): "
                    + "\(String(format: "%.3f", millis)) ms, "
                    + "\(String(format: "%.1f", bytes / (millis / 1_000) / 1e9)) GB/s, "
                    + "worst relative vs shipped 64 \(String(format: "%.2e", worst))"
            )
        }

        // The bit-pattern decodes are the shipped ones exactly, so the
        // production swap cannot move a single output bit at the shipped width.
        let shippedSixtyFour = try XCTUnwrap(arms.first { $0.0 == "shipped 64" })
        let bitsSixtyFour = try XCTUnwrap(arms.first { $0.0 == "bits 64" })
        for index in 0..<hidden {
            XCTAssertEqual(
                bitsSixtyFour.2[index].bitPattern, shippedSixtyFour.2[index].bitPattern,
                "the bit-pattern decode must be byte-identical at the shipped width, "
                    + "column \(index)"
            )
        }
        // A width is another accumulation order, so it is bounded, not exact.
        // The block kernel reorders MORE (a block's values add in order, blocks
        // round-robin, and a lane's blocks are contiguous) and still lands at
        // 2.1e-7 against the row kernel -- 48x inside the visit's bar -- so one
        // bound covers every arm and no downstream bar moves for this either.
        for (label, _, output) in arms where label != "shipped 64" {
            let bar = 1e-5
            for index in 0..<hidden {
                let expected = reference.2[index]
                let scale = max(abs(expected), 1e-6)
                XCTAssertLessThanOrEqual(
                    Double(abs(output[index] - expected) / scale), bar,
                    "\(label) column \(index)"
                )
            }
        }
        withExtendedLifetime(downInput) {}
    }

    // MARK: What weight-only FP8 would save on the dense projections

    /// Prices weight-only FP8 on the six dense projections BEFORE anything is
    /// built.
    ///
    /// Opt-in: `touch /tmp/dynamoe_inkling2_projection_fp8`.
    ///
    /// A visit reads six dense projections -- the query up, the key and value
    /// downs, the output up, the attention gate and the router -- and at the
    /// published widths they are 52.5 MB of BF16 a visit, read at 315-489 GB/s,
    /// which the journal established is this machine's coalesced ceiling
    /// (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #53"), so no kernel form is left
    /// on them and the only lever is BYTES: weight-only FP8 (E4M3 values, one
    /// E8M0 scale per 32x32 block) halves them. This case prices that swap on
    /// the published widths -- the shipped `bf16_gemv_rows` against
    /// `dsv41_fp8_block32_gemv_rows`, one activation row, resident buffers,
    /// arms rotated inside every round, best of N -- before a production path
    /// exists.
    ///
    /// Every shape runs over EIGHT distinct copies of its own bytes, one per
    /// dispatch, because a repeat of one copy would read L2 and price a rate no
    /// visit sees (slice 53's method). Both arms are checked against a host dot
    /// over their own bytes first, so a wrong scale row, offset or stride is a
    /// failure rather than a fast number. The two arms read DIFFERENT bytes (a
    /// BF16 fixture and an E4M3 code pattern), so their outputs are each checked
    /// against their own bytes and never against each other: this case prices a
    /// rate, and the quality question belongs to a gate of its own.
    func testWhatWeightOnlyFP8WouldSaveOnTheSixDenseProjections() throws {
        let marker = "/tmp/dynamoe_inkling2_projection_fp8"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("touch \(marker) to price weight-only FP8 on the dense projections")
        }
        let (device, library, queue) = try environment()

        // The six projections a visit reads, at the published widths: the query
        // up and the gate are 24 heads of 128 over hidden, the key and value
        // downs are 8 KV heads, the output up lifts the 24 heads back to
        // hidden, and the router scores 128 experts.
        let shapes: [(name: String, outDim: Int, inDim: Int)] = [
            ("attnWqDu", 3_072, 2_304), ("attnWkDv", 1_024, 2_304),
            ("attnWvDv", 1_024, 2_304), ("attnWoUd", 2_304, 3_072),
            ("attnGate", 3_072, 2_304), ("routerWeight", 128, 2_304),
        ]
        let copies = 8
        let activation = values(3_072, seed: 71)
        let input = try buffer(device, activation)
        let output = try buffer(device, [Float](repeating: 0, count: 3_072))

        struct Bank {
            let name: String
            let outDim: Int
            let inDim: Int
            let weights: [Float]
            let codes: [UInt8]
            let scales: [UInt8]
            let bf16Buffer: MTLBuffer
            let codeBuffer: MTLBuffer
            let scaleBuffer: MTLBuffer
            var bytesPerCopy: Int { outDim * inDim }
            var scalesPerCopy: Int { (outDim / 32) * (inDim / 32) }
        }

        var banks: [Bank] = []
        for (index, shape) in shapes.enumerated() {
            let count = shape.outDim * shape.inDim
            let weights = values(count, seed: 101 + index).map { Inkling2Element.roundToBF16($0) }
            let blockCount = shape.inDim / 32
            let rowBlocks = shape.outDim / 32
            // A deterministic, wide E4M3 code pattern (no 0x7F NaN and no zero
            // block) and one E8M0 scale per 32x32 block, so the FP8 arm reads
            // real bytes at the published width.
            var codes = [UInt8](repeating: 0, count: count)
            for at in 0..<count { codes[at] = UInt8(1 + ((at &* 37) &+ index * 11) % 0x7E) }
            var scales = [UInt8](repeating: 0, count: rowBlocks * blockCount)
            for block in 0..<(rowBlocks * blockCount) { scales[block] = UInt8(120 + (block % 3)) }

            var bits = [UInt16](repeating: 0, count: count * copies)
            var allCodes = [UInt8](repeating: 0, count: count * copies)
            var allScales = [UInt8](repeating: 0, count: scales.count * copies)
            for copy in 0..<copies {
                for at in 0..<count {
                    bits[copy * count + at] = UInt16(truncatingIfNeeded: weights[at].bitPattern >> 16)
                }
                allCodes.replaceSubrange(copy * count..<(copy + 1) * count, with: codes)
                allScales.replaceSubrange(
                    copy * scales.count..<(copy + 1) * scales.count, with: scales
                )
            }
            let bf16Buffer = try XCTUnwrap(device.makeBuffer(
                bytes: bits, length: bits.count * 2, options: .storageModeShared
            ))
            let codeBuffer = try XCTUnwrap(device.makeBuffer(
                bytes: allCodes, length: allCodes.count, options: .storageModeShared
            ))
            let scaleBuffer = try XCTUnwrap(device.makeBuffer(
                bytes: allScales, length: allScales.count, options: .storageModeShared
            ))
            banks.append(Bank(
                name: shape.name, outDim: shape.outDim, inDim: shape.inDim,
                weights: weights, codes: codes, scales: scales,
                bf16Buffer: bf16Buffer, codeBuffer: codeBuffer, scaleBuffer: scaleBuffer
            ))
        }

        let bf16Pipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "bf16_gemv_rows"))
        ))
        let fp8Pipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "dsv41_fp8_block32_gemv_rows"))
        ))
        let fastPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_fp8_block32_gemv_rows"))
        ))
        let partials = 32 * MemoryLayout<Float>.stride
        // The fast decode's threadgroup memory: a 256-entry table (the code
        // byte IS the index), then one partial per 32 lanes (four row sets in
        // the four-row form).
        let fastShared = (256 + 32) * MemoryLayout<Float>.stride

        func dispatchBF16(_ encoder: MTLComputeCommandEncoder, _ bank: Bank, copy: Int) {
            var offset = UInt64(copy * bank.bytesPerCopy * 2)
            var inDim = UInt32(bank.inDim)
            var outDim = UInt32(bank.outDim)
            var zero = UInt32(0)
            encoder.setComputePipelineState(bf16Pipeline)
            encoder.setBuffer(bank.bf16Buffer, offset: 0, index: 0)
            encoder.setBuffer(input, offset: 0, index: 1)
            encoder.setBuffer(output, offset: 0, index: 2)
            encoder.setBytes(&offset, length: 8, index: 3)
            encoder.setBytes(&inDim, length: 4, index: 4)
            encoder.setBytes(&outDim, length: 4, index: 5)
            encoder.setBytes(&zero, length: 4, index: 6)
            encoder.setBytes(&zero, length: 4, index: 7)
            encoder.setThreadgroupMemoryLength(partials, index: 0)
            encoder.dispatchThreadgroups(
                MTLSize(width: bank.outDim, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }

        func dispatchFP8(
            _ encoder: MTLComputeCommandEncoder, _ bank: Bank, copy: Int, lanes: Int
        ) {
            var weightOffset = UInt64(copy * bank.bytesPerCopy)
            var scaleOffset = UInt64(copy * bank.scalesPerCopy)
            var inDim = UInt32(bank.inDim)
            var outDim = UInt32(bank.outDim)
            var zero = UInt32(0)
            encoder.setComputePipelineState(fp8Pipeline)
            encoder.setBuffer(bank.codeBuffer, offset: 0, index: 0)
            encoder.setBuffer(bank.scaleBuffer, offset: 0, index: 1)
            encoder.setBuffer(input, offset: 0, index: 2)
            encoder.setBuffer(output, offset: 0, index: 3)
            encoder.setBytes(&weightOffset, length: 8, index: 4)
            encoder.setBytes(&scaleOffset, length: 8, index: 5)
            encoder.setBytes(&inDim, length: 4, index: 6)
            encoder.setBytes(&outDim, length: 4, index: 7)
            encoder.setBytes(&zero, length: 4, index: 8)
            encoder.setBytes(&zero, length: 4, index: 9)
            encoder.setThreadgroupMemoryLength(partials, index: 0)
            encoder.dispatchThreadgroups(
                MTLSize(width: bank.outDim, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: lanes, height: 1, depth: 1)
            )
        }

        /// The fast decode: the same bytes and the same buffers, with a table
        /// instead of a `pow` per value (slice 57).
        func dispatchFast(
            _ encoder: MTLComputeCommandEncoder, _ bank: Bank, copy: Int, lanes: Int
        ) {
            var weightOffset = UInt64(copy * bank.bytesPerCopy)
            var scaleOffset = UInt64(copy * bank.scalesPerCopy)
            var inDim = UInt32(bank.inDim)
            var outDim = UInt32(bank.outDim)
            var zero = UInt32(0)
            encoder.setComputePipelineState(fastPipeline)
            encoder.setBuffer(bank.codeBuffer, offset: 0, index: 0)
            encoder.setBuffer(bank.scaleBuffer, offset: 0, index: 1)
            encoder.setBuffer(input, offset: 0, index: 2)
            encoder.setBuffer(output, offset: 0, index: 3)
            encoder.setBytes(&weightOffset, length: 8, index: 4)
            encoder.setBytes(&scaleOffset, length: 8, index: 5)
            encoder.setBytes(&inDim, length: 4, index: 6)
            encoder.setBytes(&outDim, length: 4, index: 7)
            encoder.setBytes(&zero, length: 4, index: 8)
            encoder.setBytes(&zero, length: 4, index: 9)
            encoder.setThreadgroupMemoryLength(fastShared, index: 0)
            encoder.dispatchThreadgroups(
                MTLSize(width: bank.outDim, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: lanes, height: 1, depth: 1)
            )
        }

        enum Arm { case bf16, borrowed, fast }

        func runOne(_ bank: Bank, copy: Int, arm: Arm, lanes: Int) throws -> [Float] {
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            switch arm {
            case .bf16: dispatchBF16(encoder, bank, copy: copy)
            case .borrowed: dispatchFP8(encoder, bank, copy: copy, lanes: lanes)
            case .fast: dispatchFast(encoder, bank, copy: copy, lanes: lanes)
            }
            encoder.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            return read(output, bank.outDim)
        }

        // The correctness half: each arm's last row against a host dot over its
        // own bytes, in Double so the bar measures the KERNEL's rounding rather
        // than the host's.
        func expectedBF16(_ bank: Bank, row: Int) -> Double {
            var sum = 0.0
            for column in 0..<bank.inDim {
                sum += Double(bank.weights[row * bank.inDim + column]) * Double(activation[column])
            }
            return sum
        }

        func expectedFP8(_ bank: Bank, row: Int) -> Double {
            let blockCount = bank.inDim / 32
            var sum = 0.0
            for block in 0..<blockCount {
                let scale = Double(Inkling2Element.decode(
                    bank.scales[(row / 32) * blockCount + block], as: .e8m0
                ))
                var blockSum = 0.0
                for column in 0..<32 {
                    let code = bank.codes[row * bank.inDim + block * 32 + column]
                    blockSum += Double(Inkling2Element.decode(code, as: .e4m3))
                        * Double(activation[block * 32 + column])
                }
                sum += blockSum * scale
            }
            return sum
        }

        for bank in banks {
            let row = bank.outDim - 1
            let exact = try runOne(bank, copy: copies - 1, arm: .bf16, lanes: 128)
            let expected = expectedBF16(bank, row: row)
            XCTAssertLessThanOrEqual(
                abs(Double(exact[row]) - expected) / max(abs(expected), 1e-6), 1e-4,
                "\(bank.name) bf16 row \(row) is not the host dot"
            )
            let quantizedExpected = expectedFP8(bank, row: row)
            for (arm, lanes) in [(Arm.borrowed, 64), (.fast, 32), (.fast, 64)] {
                let quantized = try runOne(bank, copy: copies - 1, arm: arm, lanes: lanes)
                XCTAssertLessThanOrEqual(
                    abs(Double(quantized[row]) - quantizedExpected)
                        / max(abs(quantizedExpected), 1e-6), 1e-4,
                    "\(bank.name) \(arm) @\(lanes) row \(row) is not the host dot over its own codes"
                )
            }
        }

        /// One arm's whole table: a command buffer per shape with `copies`
        /// dispatches, each on a distinct region, so the arm reads every byte
        /// once and nothing twice.
        func time(_ arm: Arm, lanes: Int) throws -> [Double] {
            var millis: [Double] = []
            for bank in banks {
                let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                for copy in 0..<copies {
                    switch arm {
                    case .bf16: dispatchBF16(encoder, bank, copy: copy)
                    case .borrowed: dispatchFP8(encoder, bank, copy: copy, lanes: lanes)
                    case .fast: dispatchFast(encoder, bank, copy: copy, lanes: lanes)
                    }
                }
                encoder.endEncoding()
                let began = DispatchTime.now().uptimeNanoseconds
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                if let error = commandBuffer.error { throw error }
                let cpu = Double(DispatchTime.now().uptimeNanoseconds - began) / 1_000_000
                let device = commandBuffer.gpuEndTime > commandBuffer.gpuStartTime
                    ? (commandBuffer.gpuEndTime - commandBuffer.gpuStartTime) * 1_000 : cpu
                millis.append(device)
            }
            return millis
        }

        let armNames = ["bf16", "fp8-64", "fast-32", "fast-64"]
        var best = [String: [Double]]()
        for name in armNames {
            best[name] = [Double](repeating: .greatestFiniteMagnitude, count: banks.count)
        }
        func measure(_ name: String) throws {
            let arm: Arm = name.hasPrefix("bf16")
                ? .bf16
                : (name.hasPrefix("fast") ? .fast : .borrowed)
            let lanes = arm == .bf16 ? 128 : Int(name.split(separator: "-").last!)!
            for (index, millis) in try time(arm, lanes: lanes).enumerated() {
                best[name]![index] = min(best[name]![index], millis)
            }
        }
        let rounds = 12
        for round in 0..<rounds {
            // The first-timed arm is several percent fast for being first
            // ("DSV4.1 #53"), so the order rotates instead of repeating.
            let offset = round % armNames.count
            for step in 0..<armNames.count {
                try measure(armNames[(step + offset) % armNames.count])
            }
        }

        // One command buffer per shape covers all EIGHT copies, so a shape's
        // number is eight dispatches over 8 distinct regions: bytes and time
        // are both per eight, and the per-visit column divides by eight.
        var totalBF16 = 0.0
        var totalFast = 0.0
        print("\u{1F4CA} [inkling2 projection fp8] the five projections a visit reads, published widths")
        for (index, bank) in banks.enumerated() {
            let values = Double(bank.bytesPerCopy)
            let fp8Bytes = values + Double(bank.scalesPerCopy)
            let bf16 = best["bf16"]![index]
            totalBF16 += bf16 / Double(copies)
            totalFast += best["fast-32"]![index] / Double(copies)
            var line = String(
                format: "\u{1F4CA} [inkling2 projection fp8] %@ %dx%d: bf16 %.3f ms (%.0f GB/s)",
                bank.name, bank.outDim, bank.inDim,
                bf16, values * Double(copies) * 2 / (bf16 / 1_000) / 1e9
            )
            for name in ["fp8-64", "fast-32", "fast-64"] {
                let millis = best[name]![index]
                line += String(
                    format: " | %@ %.3f ms (%.0f GB/s) %.2fx",
                    name, millis, fp8Bytes * Double(copies) / (millis / 1_000) / 1e9, bf16 / millis
                )
            }
            print(line)
        }
        print(String(
            format: "\u{1F4CA} [inkling2 projection fp8] one visit: bf16 %.3f ms, fast %.3f ms; "
                + "a position (48 visits): %.2f -> %.2f ms, saving %.2f ms (%.1f%%)",
            totalBF16, totalFast, totalBF16 * 48, totalFast * 48,
            (totalBF16 - totalFast) * 48, 100 * (totalBF16 - totalFast) / totalBF16
        ))
    }

    // MARK: The weight-only FP8 projections

    /// The quantizer kernel and the shipped FP8 projection, pinned against the
    /// host rule at the published widths (slice 57).
    ///
    /// Two claims, one case, because the second depends on the first: the
    /// quantizer has to write `Inkling2ProjectionQuantization`'s BYTES (a scale
    /// one exponent too small saturates a block, one too large throws a mantissa
    /// away), and the projection has to compute the dot product over those
    /// bytes. The five published shapes are the ones the walk dispatches, and a
    /// small sixth matrix carries the rule's edges: a block of zeros, a block
    /// whose ratio lands exactly on a power of two, and values down in the
    /// format's subnormal range.
    ///
    /// The fixture is BF16-ROUNDED before it is quantized, because the kernel
    /// reads BF16 bits and a host rule fed the unrounded Floats would be
    /// comparing two different matrices.
    func testTheQuantizerAndTheShippedFP8ProjectionMatchTheHostRule() throws {
        let (device, library, queue) = try environment()

        let shapes: [(name: String, role: Inkling2TensorRole, layer: Int, rows: Int, columns: Int)] = [
            ("attnWqDu", .attnWqDu, 0, 3_072, 2_304),
            ("attnWkDv", .attnWkDv, 0, 1_024, 2_304),
            ("attnWvDv", .attnWvDv, 0, 1_024, 2_304),
            ("attnWoUd", .attnWoUd, 0, 2_304, 3_072),
            ("attnGate", .attnGate, 0, 3_072, 2_304),
            // The edges, on a layer the published roles above do not use.
            ("edges", .attnWkDv, 1, 64, 96),
        ]

        /// Values spread over 2^-8 ... 2^3 with both signs, so no block's scale
        /// can be a rounded accident.
        func fixture(_ count: Int, seed: Int) -> [Float] {
            (0..<count).map { index in
                let mixed = (index &* 37 &+ seed &* 101) % 97
                let sign: Float = (index &+ seed) % 3 == 0 ? -1 : 1
                let exponent = (index &* 7 &+ seed) % 12 - 8
                return Inkling2Element.roundToBF16(
                    sign * (0.5 + Float(mixed) / 97) * powf(2, Float(exponent))
                )
            }
        }

        var sources: [Inkling2QuantizedProjections.Source] = []
        var fixtures: [[Float]] = []
        for (index, shape) in shapes.enumerated() {
            var values = fixture(shape.rows * shape.columns, seed: 30 + index)
            if shape.name == "edges" {
                // Block 0 of the first row-block: zeros. Its neighbour: a value
                // that makes the ratio exactly 448 (2^0 * 448).
                for row in 0..<32 {
                    for column in 0..<32 { values[row * shape.columns + column] = 0 }
                }
                values[32] = 448
                // A value below the format's smallest normal but above half its
                // subnormal step, i.e. a code in the subnormal range.
                values[33] = Inkling2Element.roundToBF16(0x1p-8)
            }
            fixtures.append(values)
            var bits = [UInt16](repeating: 0, count: values.count)
            for at in 0..<values.count { bits[at] = UInt16(values[at].bitPattern >> 16) }
            let buffer = try XCTUnwrap(device.makeBuffer(
                bytes: bits, length: bits.count * 2, options: .storageModeShared
            ))
            sources.append(Inkling2QuantizedProjections.Source(
                role: shape.role, layer: shape.layer, buffer: buffer, offset: 0,
                rows: shape.rows, columns: shape.columns
            ))
        }

        let store = try Inkling2QuantizedProjections.quantize(
            sources, device: device, queue: queue, library: library
        )
        XCTAssertGreaterThan(store.bytes, 0)
        XCTAssertLessThanOrEqual(store.seconds, 10, "the load's quantization is not a daemon")

        let codes = Array(UnsafeBufferPointer(
            start: store.codes.contents().bindMemory(to: UInt8.self, capacity: store.codes.length),
            count: store.codes.length
        ))
        let scales = Array(UnsafeBufferPointer(
            start: store.scales.contents().bindMemory(to: UInt8.self, capacity: store.scales.length),
            count: store.scales.length
        ))

        for (index, shape) in shapes.enumerated() {
            let entry = try XCTUnwrap(
                store.entry(shape.role, layer: shape.layer), "no entry for \(shape.name)"
            )
            XCTAssertEqual(entry.rows, shape.rows)
            XCTAssertEqual(entry.columns, shape.columns)
            XCTAssertEqual(entry.weightOffset % 16, 0, "a codes entry must be 16-byte aligned")
            XCTAssertEqual(entry.scaleOffset % 16, 0, "a scales entry must be 16-byte aligned")

            // The quantizer, against the host rule, byte for byte. Aggregated:
            // a mismatch is reported as a count plus the first few with their
            // block's scale, because a per-element assertion over 26M values is
            // both slow and unreadable.
            let expected = Inkling2ProjectionQuantization.quantize(
                fixtures[index], rows: shape.rows, columns: shape.columns
            )
            let blockCount = (shape.rows / 32) * (shape.columns / 32)
            var scaleMismatches = 0
            for at in 0..<blockCount where scales[Int(entry.scaleOffset) + at] != expected.scales[at] {
                scaleMismatches += 1
            }
            XCTAssertEqual(scaleMismatches, 0, "\(shape.name): \(scaleMismatches) scale byte(s) differ")
            var codeMismatches = 0
            var reports: [String] = []
            for at in 0..<(shape.rows * shape.columns) {
                let actual = codes[Int(entry.weightOffset) + at]
                guard actual != expected.codes[at] else { continue }
                codeMismatches += 1
                if reports.count < 6 {
                    let row = at / shape.columns
                    let column = at % shape.columns
                    let block = (row / 32) * (shape.columns / 32) + column / 32
                    reports.append(
                        "row \(row) column \(column): store \(actual) host \(expected.codes[at]) "
                            + "store scale \(scales[Int(entry.scaleOffset) + block]) "
                            + "host scale \(expected.scales[block]) "
                            + "source \(fixtures[index][at])"
                    )
                }
            }
            XCTAssertEqual(
                codeMismatches, 0,
                "\(shape.name): \(codeMismatches) code(s) differ; first: \(reports)"
            )
        }

        // The projection, against a host dot over the STORE's own bytes.
        let activation = fixture(3_072, seed: 77)
        let input = try buffer(device, activation)
        let output = try buffer(device, [Float](repeating: 0, count: 3_072))
        let pipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: Inkling2MetalForward.fp8ProjectionKernelName))
        ))
        // The MXFP8 sibling, pinned by the DeepSeek port, over the SAME bytes:
        // it is the control that says whether a difference is this kernel's or
        // this test's.
        let siblingPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "dsv41_fp8_block32_gemv_rows"))
        ))
        for shape in shapes {
            let entry = try XCTUnwrap(store.entry(shape.role, layer: shape.layer))
            let arena = Inkling2ScalarArena(device: device)
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            Inkling2MetalForward.encodeFP8Projection(
                encoder, pipeline: pipeline, store: store,
                weightOffset: entry.weightOffset, scaleOffset: entry.scaleOffset,
                input: input, inputOffset: 0, output: output, outputOffset: 0,
                rows: shape.rows, columns: shape.columns, positions: 1, slotPositions: 1,
                lanes: Inkling2MetalForward.fp8ProjectionLanes, arena: arena
            )
            encoder.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            let produced = read(output, shape.rows)
            // The sibling's arm, into a second output buffer.
            let siblingOut = try buffer(device, [Float](repeating: 0, count: 3_072))
            let second = try XCTUnwrap(queue.makeCommandBuffer())
            let secondEncoder = try XCTUnwrap(second.makeComputeCommandEncoder())
            let siblingArena = Inkling2ScalarArena(device: device)
            var zero = UInt32(0)
            secondEncoder.setComputePipelineState(siblingPipeline)
            secondEncoder.setBuffer(store.codes, offset: 0, index: 0)
            secondEncoder.setBuffer(store.scales, offset: 0, index: 1)
            secondEncoder.setBuffer(input, offset: 0, index: 2)
            secondEncoder.setBuffer(siblingOut, offset: 0, index: 3)
            siblingArena.bind(entry.weightOffset, to: secondEncoder, index: 4)
            siblingArena.bind(entry.scaleOffset, to: secondEncoder, index: 5)
            siblingArena.bind(UInt32(shape.columns), to: secondEncoder, index: 6)
            siblingArena.bind(UInt32(shape.rows), to: secondEncoder, index: 7)
            secondEncoder.setBytes(&zero, length: 4, index: 8)
            secondEncoder.setBytes(&zero, length: 4, index: 9)
            secondEncoder.setThreadgroupMemoryLength(32 * MemoryLayout<Float>.stride, index: 0)
            secondEncoder.dispatchThreadgroups(
                MTLSize(width: shape.rows, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
            secondEncoder.endEncoding()
            second.commit()
            second.waitUntilCompleted()
            if let error = second.error { throw error }
            let sibling = read(siblingOut, shape.rows)
            let blockCount = shape.columns / 32
            for row in [0, shape.rows / 2, shape.rows - 1] {
                var expected = 0.0
                for block in 0..<blockCount {
                    let scale = Double(Inkling2Element.decode(
                        scales[Int(entry.scaleOffset) + (row / 32) * blockCount + block],
                        as: .e8m0
                    ))
                    var blockSum = 0.0
                    for column in 0..<32 {
                        let code = codes[
                            Int(entry.weightOffset) + row * shape.columns + block * 32 + column
                        ]
                        blockSum += Double(Inkling2Element.decode(code, as: .e4m3))
                            * Double(activation[block * 32 + column])
                    }
                    expected += blockSum * scale
                }
                print(String(
                    format: "📊 [inkling2 fp8 pin] %@ row %d: host %.4f, shipped %.4f, sibling %.4f",
                    shape.name, row, expected, produced[row], sibling[row]
                ))
                XCTAssertLessThanOrEqual(
                    abs(Double(produced[row]) - expected) / max(abs(expected), 1e-6), 1e-4,
                    "\(shape.name) row \(row) is not the host dot over the store's bytes"
                )
                XCTAssertLessThanOrEqual(
                    abs(Double(sibling[row]) - expected) / max(abs(expected), 1e-6), 1e-4,
                    "\(shape.name) row \(row): the pinned sibling disagrees with the host"
                )
            }
        }
        withExtendedLifetime(fixtures) {}
    }

    /// The head's entry answers a SUB-RANGE of its own rows (slice 62).
    ///
    /// The unembedding is published as one 201,024-row matrix and the dispatch
    /// reads its first `unpaddedVocabSize` rows, so the store's head entry is
    /// built at the tensor's shape and a prefix of it is bound. That is only
    /// correct if the quantizer lays the rows out row-major with the scale grid
    /// following the same row order -- a transposed or re-blocked layout would
    /// answer plausible numbers for a prefix squared off at a block boundary,
    /// which is exactly the shape a smaller fixture has.
    ///
    /// So the matrix here is 96 rows by 64 columns (three scale rows of two
    /// blocks) and it is dispatched THREE ways: all 96 rows, the first 64, and
    /// the first 32 -- the last two with `outDim` smaller than the entry, which
    /// is the head's own call. Every answer is checked against a host dot over
    /// the store's OWN bytes, and against the tail rows too, so "the first N"
    /// cannot pass by the whole table being right for the wrong reason.
    func testTheHeadEntryAnswersASubRangeOfItsOwnRows() throws {
        let (device, library, queue) = try environment()
        let rows = 96, columns = 64
        // Signed, wide-range values: E4M3's exponent range and the E8M0 block
        // scale are the point, so a table of ones would pin nothing.
        var matrix = [Float](repeating: 0, count: rows * columns)
        for row in 0..<rows {
            for column in 0..<columns {
                let sign: Float = (row + column) % 3 == 0 ? -1 : 1
                let magnitude = Float((row * 7 + column * 5) % 23) + 0.5
                matrix[row * columns + column] = sign * magnitude / Float(1 << (row % 5))
            }
        }
        var bits = [UInt16](repeating: 0, count: matrix.count)
        for at in 0..<matrix.count { bits[at] = UInt16(matrix[at].bitPattern >> 16) }
        let source = try XCTUnwrap(device.makeBuffer(
            bytes: bits, length: bits.count * 2, options: .storageModeShared
        ))
        let store = try Inkling2QuantizedProjections.quantize(
            [Inkling2QuantizedProjections.Source(
                role: .lmHead, layer: Inkling2QuantizedProjections.headLayer,
                buffer: source, offset: 0, rows: rows, columns: columns
            )],
            device: device, queue: queue, library: library
        )
        let entry = try XCTUnwrap(
            store.entry(.lmHead, layer: Inkling2QuantizedProjections.headLayer),
            "the head's entry is filed under its sentinel"
        )
        XCTAssertEqual(entry.rows, rows)
        XCTAssertEqual(entry.columns, columns)
        XCTAssertEqual(entry.weightOffset, 0)
        XCTAssertEqual(entry.weightOffset % 16, 0)
        XCTAssertEqual(entry.scaleOffset % 16, 0)
        // The sentinel cannot be a real layer, or a projection's entry would be
        // overwritten by the head's (or answered in its place).
        XCTAssertNil(
            store.entry(.lmHead, layer: 0),
            "layer 0 must not answer the head's entry"
        )
        XCTAssertLessThan(
            Inkling2QuantizedProjections.headLayer, 0,
            "the sentinel is negative so it cannot collide with a layer"
        )

        let expected = Inkling2ProjectionQuantization.quantize(
            matrix, rows: rows, columns: columns
        )
        let codes = Array(UnsafeBufferPointer(
            start: store.codes.contents().bindMemory(to: UInt8.self, capacity: store.codes.length),
            count: store.codes.length
        ))
        let scales = Array(UnsafeBufferPointer(
            start: store.scales.contents().bindMemory(to: UInt8.self, capacity: store.scales.length),
            count: store.scales.length
        ))
        var codeMismatches = 0
        for at in 0..<(rows * columns)
        where codes[Int(entry.weightOffset) + at] != expected.codes[at] {
            codeMismatches += 1
        }
        XCTAssertEqual(codeMismatches, 0, "the head's codes are the host quantizer's")
        let scaleCount = (rows / 32) * (columns / 32)
        var scaleMismatches = 0
        for at in 0..<scaleCount
        where scales[Int(entry.scaleOffset) + at] != expected.scales[at] {
            scaleMismatches += 1
        }
        XCTAssertEqual(scaleMismatches, 0, "the head's scales are the host quantizer's")

        let activation = values(columns, seed: 91)
        let input = try buffer(device, activation)
        let output = try buffer(device, [Float](repeating: 0, count: rows))
        let pipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(
                library.makeFunction(name: Inkling2MetalForward.fp8ProjectionKernelName)
            )
        ))
        let blockCount = columns / 32
        var previous: [Float] = []
        for dispatched in [rows, 64, 32] {
            let arena = Inkling2ScalarArena(device: device)
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            Inkling2MetalForward.encodeFP8Projection(
                encoder, pipeline: pipeline, store: store,
                weightOffset: entry.weightOffset, scaleOffset: entry.scaleOffset,
                input: input, inputOffset: 0, output: output, outputOffset: 0,
                rows: dispatched, columns: columns, positions: 1, slotPositions: 1,
                lanes: Inkling2MetalForward.headFP8Lanes, arena: arena
            )
            encoder.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            let produced = read(output, rows)
            for row in [0, dispatched / 2, dispatched - 1, dispatched] where row < rows {
                var expectedDot = 0.0
                for block in 0..<blockCount {
                    let scale = Double(Inkling2Element.decode(
                        scales[Int(entry.scaleOffset) + (row / 32) * blockCount + block],
                        as: .e8m0
                    ))
                    var blockSum = 0.0
                    for column in 0..<32 {
                        let code = codes[
                            Int(entry.weightOffset) + row * columns + block * 32 + column
                        ]
                        blockSum += Double(Inkling2Element.decode(code, as: .e4m3))
                            * Double(activation[block * 32 + column])
                    }
                    expectedDot += blockSum * scale
                }
                if row < dispatched {
                    let moved = abs(Double(produced[row]) - expectedDot)
                    XCTAssertLessThanOrEqual(
                        moved / Swift.max(abs(expectedDot), 1e-6), 1e-4,
                        "\(dispatched) rows: row \(row) disagrees with the host dot"
                    )
                } else {
                    // Past the dispatch the buffer must still hold what the
                    // PREVIOUS dispatch wrote -- a kernel whose grid arithmetic
                    // ran `row % outDim` would have wrapped instead.
                    XCTAssertEqual(
                        produced[row], previous[row],
                        "\(dispatched) rows: the dispatch wrote past its own grid"
                    )
                }
            }
            previous = produced
        }
        withExtendedLifetime(matrix) {}
    }

    /// The slot form computes the per-position kernel's product, on the store's
    /// own bytes, at eight positions (slice 64).
    ///
    /// It is a second kernel for the same dot product, so the reference is the
    /// HOST rule over the store's bytes -- comparing it with the per-position
    /// kernel would only prove two dispatches agree with each other. The
    /// summation order deliberately differs (one accumulator per position
    /// instead of two chains of sixteen), so the bar is relative.
    ///
    /// What makes it fail for a plausible bug rather than pass for a fixture:
    /// the eight positions carry DIFFERENT activation rows (a kernel that read
    /// position 0's row for every group passes a one-position case and fails
    /// here), the weight rows differ one from the next, and one whole row block
    /// is all zeros so the quantizer's zero scale byte is read as +0.0 rather
    /// than as a huge exponent.
    func testTheFP8SlotProjectionMatchesTheHostRuleAtEightPositions() throws {
        let (device, library, queue) = try environment()
        let shapes: [(name: String, rows: Int, columns: Int)] = [
            ("blocks", 96, 96),
            ("published", 1_024, 2_304),
            ("oneblock", 32, 32),
        ]

        /// Values over 2^-7 ... 2^2 with both signs and a row-to-row pattern, so
        /// no block's E8M0 scale is a rounded accident.
        func fixture(_ count: Int, seed: Int) -> [Float] {
            (0..<count).map { index in
                let mixed = (index &* 53 &+ seed &* 17) % 89
                let sign: Float = (index &+ seed) % 5 == 0 ? -1 : 1
                let exponent = (index &* 3 &+ seed) % 10 - 7
                return Inkling2Element.roundToBF16(
                    sign * (0.25 + Float(mixed) / 89) * powf(2, Float(exponent))
                )
            }
        }

        var sources: [Inkling2QuantizedProjections.Source] = []
        for (index, shape) in shapes.enumerated() {
            var values = fixture(shape.rows * shape.columns, seed: 90 + index)
            if index == 0 {
                for column in 0..<shape.columns { values[column] = 0 }
            }
            var bits = [UInt16](repeating: 0, count: values.count)
            for at in 0..<values.count { bits[at] = UInt16(values[at].bitPattern >> 16) }
            let buffer = try XCTUnwrap(device.makeBuffer(
                bytes: bits, length: bits.count * 2, options: .storageModeShared
            ))
            sources.append(Inkling2QuantizedProjections.Source(
                role: .attnWkDv, layer: index, buffer: buffer, offset: 0,
                rows: shape.rows, columns: shape.columns
            ))
        }
        let store = try Inkling2QuantizedProjections.quantize(
            sources, device: device, queue: queue, library: library
        )
        let codes = Array(UnsafeBufferPointer(
            start: store.codes.contents().bindMemory(to: UInt8.self, capacity: store.codes.length),
            count: store.codes.length
        ))
        let scales = Array(UnsafeBufferPointer(
            start: store.scales.contents().bindMemory(to: UInt8.self, capacity: store.scales.length),
            count: store.scales.length
        ))
        let slotPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(
                library.makeFunction(name: Inkling2MetalForward.fp8ProjectionSlotKernelName)
            )
        ))
        let perPositionPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(
                library.makeFunction(name: Inkling2MetalForward.fp8ProjectionKernelName)
            )
        ))

        let positions = 8
        for (index, shape) in shapes.enumerated() {
            let entry = try XCTUnwrap(store.entry(.attnWkDv, layer: index))
            let activation = fixture(positions * shape.columns, seed: 7 + index)
            let input = try buffer(device, activation)
            let slotOutput = try buffer(
                device, [Float](repeating: 0, count: positions * shape.rows)
            )
            let walkOutput = try buffer(
                device, [Float](repeating: 0, count: positions * shape.rows)
            )

            func dispatch(
                into output: MTLBuffer, pipeline: MTLComputePipelineState, slotPositions: Int
            ) throws {
                let arena = Inkling2ScalarArena(device: device)
                let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                Inkling2MetalForward.encodeFP8Projection(
                    encoder, pipeline: pipeline, store: store,
                    weightOffset: entry.weightOffset, scaleOffset: entry.scaleOffset,
                    input: input, inputOffset: 0, output: output, outputOffset: 0,
                    rows: shape.rows, columns: shape.columns, positions: positions,
                    slotPositions: slotPositions,
                    lanes: Inkling2MetalForward.fp8ProjectionLanes, arena: arena
                )
                encoder.endEncoding()
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                if let error = commandBuffer.error { throw error }
            }
            try dispatch(into: slotOutput, pipeline: slotPipeline, slotPositions: 8)
            try dispatch(into: walkOutput, pipeline: perPositionPipeline, slotPositions: 1)
            let slot = read(slotOutput, positions * shape.rows)
            let walk = read(walkOutput, positions * shape.rows)

            // The host rule over the STORE's bytes, at every position's first
            // row, its middle row and its last (a full sweep of every row would
            // be 8 x 1,024 x 2,304 decodes for the published shape).
            let blockCount = shape.columns / 32
            let sampledRows = Set([0, shape.rows / 2, shape.rows - 1])
            var worstHost = 0.0
            var worstWalk = 0.0
            var scale = 0.0
            for position in 0..<positions {
                for row in sampledRows {
                    var expected = 0.0
                    for block in 0..<blockCount {
                        let blockScale = Double(Inkling2Element.decode(
                            scales[Int(entry.scaleOffset) + (row / 32) * blockCount + block],
                            as: .e8m0
                        ))
                        var blockSum = 0.0
                        for column in 0..<32 {
                            let code = codes[
                                Int(entry.weightOffset) + row * shape.columns + block * 32 + column
                            ]
                            blockSum += Double(Inkling2Element.decode(code, as: .e4m3))
                                * Double(activation[position * shape.columns + block * 32 + column])
                        }
                        expected += blockSum * blockScale
                    }
                    let produced = Double(slot[position * shape.rows + row])
                    worstHost = Swift.max(worstHost, abs(produced - expected))
                    worstWalk = Swift.max(
                        worstWalk, abs(produced - Double(walk[position * shape.rows + row]))
                    )
                    scale = Swift.max(scale, abs(expected))
                }
            }
            XCTAssertGreaterThan(scale, 0, "\(shape.name): the fixture produced no signal")
            XCTAssertLessThan(
                worstHost / scale, 1e-5,
                "\(shape.name): the slot form disagrees with the host dot"
            )
            XCTAssertLessThan(
                worstWalk / scale, 1e-5,
                "\(shape.name): the slot form disagrees with the per-position kernel"
            )
            // Position 1's rows must not be position 0's: a kernel that read the
            // first activation row for every group would pass both bars above
            // only if this were zero.
            var positionGap = 0.0
            for row in sampledRows {
                positionGap = Swift.max(
                    positionGap,
                    abs(Double(slot[row]) - Double(slot[shape.rows + row]))
                )
            }
            XCTAssertGreaterThan(positionGap / scale, 1e-3, "\(shape.name): the position axis is flat")
        }
    }

    /// The fused route form computes the per-route form's bits (slice 56).
    ///
    /// The mixture's route axis used to live in a host loop: four kernels per
    /// route, thirty-two launches a visit, 74% of the dispatch census. Slice 56
    /// puts the route on the grid's y axis, and that is only a shape change if
    /// nothing in a thread's arithmetic moves -- every threadgroup must run the
    /// same body on the same plan entry its per-route dispatch ran on, and the
    /// fold must add route r to the sum routes 0..r-1 built. This case is the
    /// proof, not the argument: both arms read the SAME slot bytes, the same
    /// plan and the same activation, and every final accumulator value has to be
    /// BIT-identical.
    ///
    /// Three things make it fail for a plausible bug rather than pass for a
    /// fixture: the plan's slots are shuffled (a kernel that folded its own
    /// route index instead of the plan's entry reads another expert), the
    /// weights are signed and distinct (a fold that reversed the route order
    /// moves a rounding), and both published quantizations run -- NVFP4 with a
    /// per-expert outer scale and MXFP8 with none -- because the checkpoint
    /// mixes them. A three-route mixture runs too: the grid's height is the
    /// route count, and a kernel that read it from the config instead would
    /// fold rows it does not have.
    func testTheFusedMixtureRoutesComputeThePerRouteBits() throws {
        let (device, library, queue) = try environment()
        let hidden = 2_304, intermediate = 1_152

        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            try XCTUnwrap(try device.makeComputePipelineState(
                function: XCTUnwrap(library.makeFunction(name: name))
            ))
        }
        let planned = try pipeline(Inkling2ExpertRowDispatch.planKernelName)
        // The ARITHMETIC form is this gate's reference: slice 71 shipped the
        // lookup, so `plannedRoutesKernelName` is now the table and the control
        // is the name that computes it.
        let plannedRoutes = try pipeline(
            Inkling2ExpertRowDispatch.arithmeticPlannedRoutesKernelName
        )
        let swiglu = try pipeline("inkling_softcapped_swiglu_interleaved_f32")
        let swigluRoutes = try pipeline("inkling_softcapped_swiglu_interleaved_routes_f32")
        let accumulate = try pipeline("inkling_weighted_accumulate_plan_f32")
        let accumulateRoutes = try pipeline("inkling_weighted_accumulate_plan_routes_f32")
        // Slice 71's decode table, built from the rule the arithmetic computes.
        let decodeValues = Inkling2ExpertRowDispatch.decodeTableValues()
        let decodeTable = try XCTUnwrap(device.makeBuffer(
            length: decodeValues.count * MemoryLayout<Float>.stride,
            options: .storageModeShared
        ))
        decodeValues.withUnsafeBytes { source in
            if let base = source.baseAddress {
                decodeTable.contents().copyMemory(from: base, byteCount: source.count)
            }
        }

        // The two published layouts, at the published widths. The gate/up and
        // down regions have different strides in BOTH, so a kernel that used one
        // region's stride for the other is a wrong value.
        let cases: [(name: String, layout: Inkling2ExpertQuantLayout, geometry: Inkling2ExpertSlotGeometry)] = [
            ("nvfp4", .nvfp4, try XCTUnwrap(Inkling2ExpertSlotGeometry.make(
                gateUpRows: 2 * intermediate, gateUpRowStride: hidden / 2,
                gateUpScaleRowStride: hidden / 16,
                downRows: hidden, downRowStride: intermediate / 2,
                downScaleRowStride: intermediate / 16
            ))),
            ("mxfp8", .mxfp8, try XCTUnwrap(Inkling2ExpertSlotGeometry.make(
                gateUpRows: 2 * intermediate, gateUpRowStride: hidden,
                gateUpScaleRowStride: hidden / 32,
                downRows: hidden, downRowStride: intermediate,
                downScaleRowStride: intermediate / 32
            ))),
        ]

        for entry in cases {
            let layout = entry.layout
            let geometry = entry.geometry
            let address = geometry.slotAddress
            let slotBytes = geometry.slotBytes
            // Eight slots with a wide, signed byte pattern. The scale bytes
            // are chosen for the SWIGLU's OWN ENVELOPE, not for "small": its
            // `tanh(x / softcap)` returns NaN once |x| is past ~1,200 at
            // softcap 30 (the ledger's `tanh` is an exp ratio under fast math,
            // so the ratio is inf/inf), which is a fixture that has left the
            // checkpoint's value range rather than a kernel bug -- measured
            // here, twice. NVFP4 folds an outer scale of ~0.05, so E4M3 scales
            // near 2^0 (56..60) land the gate at ~200; MXFP8 has no outer
            // scale, so its E8M0 bytes are 116..120 (2^-11..2^-7) and the gate
            // lands in single digits -- the range a real mixture runs in.
            let slotCount = 8
            let slotBuffer = try XCTUnwrap(
                device.makeBuffer(length: slotCount * slotBytes, options: .storageModeShared)
            )
            let slotPointer = slotBuffer.contents()
                .bindMemory(to: UInt8.self, capacity: slotCount * slotBytes)
            for index in 0..<(slotCount * slotBytes) {
                let inSlot = index % slotBytes
                let isScale = (inSlot >= geometry.gateUpScaleOffset && inSlot < geometry.downWeightOffset)
                    || inSlot >= geometry.downScaleOffset
                slotPointer[index] = isScale
                    ? (layout == .nvfp4 ? UInt8(56 + (index &* 7) % 5)
                                         : UInt8(116 + (index &* 7) % 5))
                    : UInt8(1 + (index &* 37) % 0x7E)
            }

            // The plan: shuffled slots, signed and distinct weights, and outer
            // scales that differ per route.
            let slots: [UInt32] = [5, 0, 7, 2, 3, 6, 1, 4]
            let weights: [Float] = [0.5, -0.25, 0.375, -0.125, 0.0625, 0.25, -0.5, 0.125]
            let planValues = (0..<slotCount).map { route in
                Inkling2RouteEntry(
                    slot: slots[route],
                    outerGateUp: 0.05 + Float(route) * 0.01,
                    outerDown: 0.125 + Float(route) * 0.02,
                    weight: weights[route]
                )
            }
            let plan = try XCTUnwrap(
                device.makeBuffer(
                    bytes: planValues,
                    length: planValues.count * MemoryLayout<Inkling2RouteEntry>.stride,
                    options: .storageModeShared
                )
            )

            let input = try buffer(device, values(hidden, seed: 41))
            let gateUpSingle = try buffer(device, [Float](repeating: 0, count: 2 * intermediate))
            let intermediateSingle = try buffer(device, [Float](repeating: 0, count: intermediate))
            let downSingle = try buffer(device, [Float](repeating: 0, count: hidden))
            let accumulatorSingle = try buffer(device, [Float](repeating: 0, count: hidden))
            let gateUpRoutesBuffer = try buffer(
                device, [Float](repeating: 0, count: slotCount * 2 * intermediate)
            )
            let intermediateRoutesBuffer = try buffer(
                device, [Float](repeating: 0, count: slotCount * intermediate)
            )
            let downRoutesBuffer = try buffer(
                device, [Float](repeating: 0, count: slotCount * hidden)
            )
            let accumulatorRoutes = try buffer(device, [Float](repeating: 0, count: hidden))
            // `setBytes` takes an inout pointer, so these travel as vars.
            var intermediateConstant = UInt32(intermediate)
            var hiddenConstant = UInt32(hidden)
            var gateUpRouteStride = UInt32(2 * intermediate)
            var softcapConstant = Float(30)

            func clear(_ buffer: MTLBuffer, _ count: Int) {
                let pointer = buffer.contents().bindMemory(to: Float.self, capacity: count)
                for index in 0..<count { pointer[index] = 0 }
            }

            // One mixture through the per-route form, then the same mixture
            // through the fused form, each in ONE command buffer and each from
            // an identical starting state.
            func perRoute(_ routeCount: Int) throws -> [Float] {
                clear(accumulatorSingle, hidden)
                let arena = Inkling2ScalarArena(device: device)
                defer { arena.clear() }
                guard let command = queue.makeCommandBuffer(),
                      let encoder = command.makeComputeCommandEncoder() else {
                    throw Inkling2ForwardError.unsupported("could not make a command buffer")
                }
                do {
                    for route in 0..<routeCount {
                        Inkling2SlotProjection.encodePlanned(
                            pipeline: planned, encoder: encoder, slot: slotBuffer,
                            plan: plan, planIndex: route, slotStride: slotBytes,
                            address: address, isGateUp: true,
                            input: input, output: gateUpSingle,
                            rows: 2 * intermediate, logicalColumns: hidden,
                            layout: layout, arena: arena
                        )
                        encoder.setComputePipelineState(swiglu)
                        encoder.setBuffer(gateUpSingle, offset: 0, index: 0)
                        encoder.setBuffer(intermediateSingle, offset: 0, index: 1)
                        encoder.setBytes(&intermediateConstant, length: MemoryLayout<UInt32>.stride, index: 2)
                        encoder.setBytes(&softcapConstant, length: MemoryLayout<Float>.stride, index: 3)
                        encoder.setBytes(&softcapConstant, length: MemoryLayout<Float>.stride, index: 4)
                        encoder.dispatchThreads(
                            MTLSize(width: intermediate, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                        )
                        Inkling2SlotProjection.encodePlanned(
                            pipeline: planned, encoder: encoder, slot: slotBuffer,
                            plan: plan, planIndex: route, slotStride: slotBytes,
                            address: address, isGateUp: false,
                            input: intermediateSingle, output: downSingle,
                            rows: hidden, logicalColumns: intermediate,
                            layout: layout, arena: arena
                        )
                        encoder.setComputePipelineState(accumulate)
                        encoder.setBuffer(accumulatorSingle, offset: 0, index: 0)
                        encoder.setBuffer(downSingle, offset: 0, index: 1)
                        encoder.setBytes(&hiddenConstant, length: MemoryLayout<UInt32>.stride, index: 3)
                        encoder.setBuffer(plan, offset: 0, index: 4)
                        var planIndex = UInt32(route)
                        encoder.setBytes(&planIndex, length: MemoryLayout<UInt32>.stride, index: 5)
                        encoder.dispatchThreads(
                            MTLSize(width: hidden, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                        )
                    }
                } catch {
                    encoder.endEncoding()
                    throw error
                }
                encoder.endEncoding()
                command.commit()
                command.waitUntilCompleted()
                if let error = command.error { throw error }
                return read(accumulatorSingle, hidden)
            }
            func fused(
                _ routeCount: Int, _ routes: MTLComputePipelineState
            ) throws -> [Float] {
                clear(accumulatorRoutes, hidden)
                let arena = Inkling2ScalarArena(device: device)
                defer { arena.clear() }
                guard let command = queue.makeCommandBuffer(),
                      let encoder = command.makeComputeCommandEncoder() else {
                    throw Inkling2ForwardError.unsupported("could not make a command buffer")
                }
                do {
                    Inkling2SlotProjection.encodePlannedRoutes(
                        pipeline: routes, encoder: encoder, slot: slotBuffer,
                        plan: plan, slotStride: slotBytes,
                        address: address, isGateUp: true,
                        input: input, output: gateUpRoutesBuffer,
                        inputRouteStride: 0, outputRouteStride: 2 * intermediate,
                        routeCount: routeCount,
                        rows: 2 * intermediate, logicalColumns: hidden,
                        layout: layout, decodeTable: decodeTable, arena: arena
                    )
                    encoder.setComputePipelineState(swigluRoutes)
                    encoder.setBuffer(gateUpRoutesBuffer, offset: 0, index: 0)
                    encoder.setBuffer(intermediateRoutesBuffer, offset: 0, index: 1)
                    encoder.setBytes(&intermediateConstant, length: MemoryLayout<UInt32>.stride, index: 2)
                    encoder.setBytes(&softcapConstant, length: MemoryLayout<Float>.stride, index: 3)
                    encoder.setBytes(&softcapConstant, length: MemoryLayout<Float>.stride, index: 4)
                    encoder.setBytes(&gateUpRouteStride, length: MemoryLayout<UInt32>.stride, index: 5)
                    encoder.setBytes(&intermediateConstant, length: MemoryLayout<UInt32>.stride, index: 6)
                    encoder.dispatchThreads(
                        MTLSize(width: intermediate, height: routeCount, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                    )
                    Inkling2SlotProjection.encodePlannedRoutes(
                        pipeline: routes, encoder: encoder, slot: slotBuffer,
                        plan: plan, slotStride: slotBytes,
                        address: address, isGateUp: false,
                        input: intermediateRoutesBuffer, output: downRoutesBuffer,
                        inputRouteStride: intermediate, outputRouteStride: hidden,
                        routeCount: routeCount,
                        rows: hidden, logicalColumns: intermediate,
                        layout: layout, decodeTable: decodeTable, arena: arena
                    )
                    encoder.setComputePipelineState(accumulateRoutes)
                    encoder.setBuffer(accumulatorRoutes, offset: 0, index: 0)
                    encoder.setBuffer(downRoutesBuffer, offset: 0, index: 1)
                    encoder.setBytes(&hiddenConstant, length: MemoryLayout<UInt32>.stride, index: 3)
                    encoder.setBuffer(plan, offset: 0, index: 4)
                    var routeCountConstant = UInt32(routeCount)
                    encoder.setBytes(&routeCountConstant, length: MemoryLayout<UInt32>.stride, index: 5)
                    encoder.setBytes(&hiddenConstant, length: MemoryLayout<UInt32>.stride, index: 6)
                    encoder.dispatchThreads(
                        MTLSize(width: hidden, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                    )
                } catch {
                    encoder.endEncoding()
                    throw error
                }
                encoder.endEncoding()
                command.commit()
                command.waitUntilCompleted()
                if let error = command.error { throw error }
                return read(accumulatorRoutes, hidden)
            }

            for routeCount in [slotCount, 3] {
                let one = try perRoute(routeCount)
                // Diagnostics for the fixture: the last route's gate/up and the
                // SwiGLU output, so a NaN can be located before it is blamed on
                // the fusion.
                let gateUpProbe = read(gateUpSingle, 2 * intermediate)
                let intermediateProbe = read(intermediateSingle, intermediate)
                print(
                    "\u{1F50E} [inkling2 fusion pin] \(entry.name) \(routeCount) probe: "
                        + "gateUp \(gateUpProbe.min() ?? 0)...\(gateUpProbe.max() ?? 0) "
                        + "nan \(gateUpProbe.filter { !$0.isFinite }.count), "
                        + "intermediate \(intermediateProbe.min() ?? 0)..."
                        + "\(intermediateProbe.max() ?? 0) "
                        + "nan \(intermediateProbe.filter { !$0.isFinite }.count), "
                        + "slot \(geometry.slotBytes) B, "
                        + "gateUpStride \(address.gateUpWeightRowStride)/"
                        + "\(address.gateUpScaleRowStride), "
                        + "downStride \(address.downWeightRowStride)/"
                        + "\(address.downScaleRowStride)"
                )
                let other = try fused(routeCount, plannedRoutes)
                XCTAssertTrue(
                    one.allSatisfy { $0.isFinite },
                    "\(entry.name) \(routeCount): the PER-ROUTE arm went degenerate"
                )
                XCTAssertTrue(
                    other.allSatisfy { $0.isFinite },
                    "\(entry.name) \(routeCount): the FUSED arm went degenerate"
                )
                print(
                    "\u{1F50E} [inkling2 fusion pin] \(entry.name) \(routeCount): "
                        + "per-route \(one.min() ?? 0)...\(one.max() ?? 0), "
                        + "fused \(other.min() ?? 0)...\(other.max() ?? 0), "
                        + "nan \(one.filter { !$0.isFinite }.count)/\(other.filter { !$0.isFinite }.count)"
                )
                // The fixture must not be all zeros: two arms that both computed
                // nothing would be bit-identical for the wrong reason.
                XCTAssertGreaterThan(
                    one.map { abs($0) }.max() ?? 0, 0,
                    "\(entry.name) \(routeCount): the mixture is identically zero"
                )
                var worst = 0.0
                for column in 0..<hidden {
                    let scale = max(abs(one[column]), 1e-6)
                    worst = max(worst, Double(abs(other[column] - one[column]) / scale))
                }
                XCTAssertEqual(
                    worst, 0,
                    "\(entry.name) \(routeCount): the fused form is not the per-route form's bits"
                )
                // Slice 71: the two lookups decode the SAME eight magnitudes out
                // of a table, so their answer has to be the arithmetic's. The
                // single-value form is BIT-identical -- one 4-byte load per value
                // leaves the expression tree the compiler sees unchanged -- while
                // the pair form's two-values-per-load shifts register allocation
                // and the compiler contracts a multiply-add the other way, which
                // is a last-bit difference and nothing more. Both bars are stated
                // rather than shared, because "close" would hide a wrong table
                // entry and "equal" would fail on arithmetic that is right.
                //
                // Slice 72's two candidates join them with bars of their own.
                // The LANE TABLE gets the strict bar and meets it with zero of
                // 2,304 on all four cells -- it reads the same sixteen values
                // out of threadgroup memory, so the expression tree the compiler
                // sees is the single-value table's.
                //
                // The FOLDED form does NOT, and the reason is slice 71's lesson
                // restated: it produces the same sixteen VALUES (a separate case
                // pins every code, sign and the zero) but it is a different
                // EXPRESSION TREE, and the explicit FMA in it changes how the
                // compiler contracts `weight * scale * act`. So it lands in the
                // pair table's class -- a last-bit difference -- and gets the
                // pair table's bar rather than the one its values deserve. The
                // two MXFP8 cells read 0 for it because that path never calls
                // the FP4 decode, which is what says the difference is the
                // decode's tree and not the harness.
                // Slice 73's REGISTER table joins the lane table at the strict
                // bar: its sixteen values come back through a shuffle of the
                // same arithmetic, so its expression tree is the lane table's,
                // and a padded lane contributes exactly +0.0.
                for name in [
                    Inkling2ExpertRowDispatch.pairTablePlannedRoutesKernelName,
                    Inkling2ExpertRowDispatch.singleTablePlannedRoutesKernelName,
                    Inkling2ExpertRowDispatch.foldedPlannedRoutesKernelName,
                    Inkling2ExpertRowDispatch.laneTablePlannedRoutesKernelName,
                    Inkling2ExpertRowDispatch.regTablePlannedRoutesKernelName
                ] {
                    let lookup = try pipeline(name)
                    let decoded = try fused(routeCount, lookup)
                    XCTAssertEqual(decoded.count, other.count)
                    var moved = 0
                    var widest = 0.0
                    var widestRelative = 0.0
                    for column in 0..<other.count where decoded[column] != other[column] {
                        moved += 1
                        let delta = Double(abs(decoded[column] - other[column]))
                        widest = max(widest, delta)
                        widestRelative = max(
                            widestRelative,
                            delta / max(Double(abs(other[column])), 1e-6)
                        )
                    }
                    print(
                        "\u{1F50E} [inkling2 fusion pin] \(entry.name) \(routeCount) "
                            + "\(name): \(moved) of \(other.count) values differ, "
                            + "worst \(widest), worst relative \(widestRelative)"
                    )
                    let exact = name != Inkling2ExpertRowDispatch.pairTablePlannedRoutesKernelName
                        && name != Inkling2ExpertRowDispatch.foldedPlannedRoutesKernelName
                    if exact {
                        XCTAssertEqual(
                            moved, 0,
                            "\(entry.name) \(routeCount) \(name): \(moved) of "
                                + "\(other.count) values differ, worst \(widest)"
                        )
                    } else {
                        XCTAssertLessThan(
                            widestRelative, 1e-6,
                            "\(entry.name) \(routeCount) \(name): worst relative "
                                + "\(widestRelative) is more than a last bit"
                        )
                    }
                    XCTAssertGreaterThan(
                        decoded.map { abs($0) }.max() ?? 0, 0,
                        "\(entry.name) \(routeCount) \(name): the lookup arm is identically zero"
                    )
                }
            }
        }
    }

    /// The shipped expert row kernel and the block kernel compute the same
    /// mixture at the published slot shape.
    ///
    /// Four bodies exist for this projection: a legacy one-thread-per-row
    /// kernel, the block body slice 35 shipped, the width-1 group body slice 37
    /// chose, and the bit-pattern decode. The walk dispatches ONE of them, so a
    /// swap between them is meant to be a pure shape change -- and the two it
    /// actually competes between are compared here, on the published NVFP4 slot
    /// geometry, through the exact sequence `mlpHalf` encodes: gate/up, the
    /// softcapped SwiGLU, the down projection and the weighted fold, twice, over
    /// two experts. Both arms are encoded into one command buffer each, on the
    /// same fixture, so a difference cannot come from the bytes.
    ///
    /// Not opt-in: it costs a dozen dispatches and needs no checkpoint. The
    /// timing table that CHOOSES between the bodies is the opt-in case above,
    /// which is why this one asserts only that a choice cannot move the answer.
    func testTheShippedExpertRowKernelMatchesTheBlockKernelAtThePublishedShape() throws {
        let (device, library, queue) = try environment()
        let hidden = 2_304, intermediate = 1_152, experts = 2

        let geometry = try XCTUnwrap(Inkling2ExpertSlotGeometry.make(
            gateUpRows: 2 * intermediate, gateUpRowStride: hidden / 2,
            gateUpScaleRowStride: hidden / 16,
            downRows: hidden, downRowStride: intermediate / 2,
            downScaleRowStride: intermediate / 16
        ))
        let address = geometry.slotAddress
        let slotBytes = geometry.slotBytes
        XCTAssertEqual(slotBytes, 4_478_976, "the published slot's four ranges")

        let slotBuffer = try XCTUnwrap(
            device.makeBuffer(length: experts * slotBytes, options: .storageModeShared)
        )
        let slotPointer = slotBuffer.contents()
            .bindMemory(to: UInt8.self, capacity: experts * slotBytes)
        for index in 0..<(experts * slotBytes) {
            let inSlot = index % slotBytes
            let isScale = (inSlot >= geometry.gateUpScaleOffset && inSlot < geometry.downWeightOffset)
                || inSlot >= geometry.downScaleOffset
            // E4M3 codes 56..60 (1.0..1.5) with a small outer scale: a fixture
            // whose scales are 2^7 turns the softcapped SwiGLU into a NaN.
            slotPointer[index] = isScale
                ? UInt8(56 + (index &* 7) % 5)
                : UInt8(1 + (index &* 37) % 0x7E)
        }

        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            try XCTUnwrap(try device.makeComputePipelineState(
                function: XCTUnwrap(library.makeFunction(name: name))
            ))
        }
        // Both bodies are the ROUNDED family this comparison was measured in:
        // slice 66 made the round-free group-1 form production, and comparing it
        // with a rounded block body would price two changes at once.
        let shippedPipeline = try pipeline(Inkling2ExpertRowDispatch.roundedKernelName)
        let blockPipeline = try pipeline("inkling_expert_row_block_f32")
        let swigluPipeline = try pipeline("inkling_softcapped_swiglu_interleaved_f32")
        let accumulatePipeline = try pipeline("inkling_weighted_accumulate_f32")

        let input = try buffer(device, values(hidden, seed: 51))
        let gateUpOut = try buffer(device, [Float](repeating: 0, count: 2 * intermediate))
        let intermediateOut = try buffer(device, [Float](repeating: 0, count: intermediate))
        let downOut = try buffer(device, [Float](repeating: 0, count: hidden))
        let accumulator = try buffer(device, [Float](repeating: 0, count: hidden))
        let intermediateConstant = try buffer(device, [UInt32(intermediate)])
        let capConstant = try buffer(device, [Float(30)])
        let routeWeight = try buffer(device, [Float(0.125)])
        let countConstant = try buffer(device, [UInt32(hidden)])
        let outerScale: Float = 0.05

        /// One arm: two experts through the four dispatches each, folded into
        /// one accumulator, exactly as `encodePlannedMixture` encodes them.
        func mixture(_ pipeline: MTLComputePipelineState, threadgroup: Int) throws -> [Float] {
            let accumulatorPointer = accumulator.contents()
                .bindMemory(to: Float.self, capacity: hidden)
            for index in 0..<hidden { accumulatorPointer[index] = 0 }
            let arena = Inkling2ScalarArena(device: device)
            defer { arena.clear() }
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            for expert in 0..<experts {
                Inkling2SlotProjection.encode(
                    pipeline: pipeline, encoder: encoder,
                    slot: slotBuffer, slotBaseOffset: expert * slotBytes,
                    address: address, isGateUp: true,
                    input: input, output: gateUpOut,
                    rows: 2 * intermediate, logicalColumns: hidden,
                    layout: .nvfp4, outerScale: outerScale,
                    threadgroup: threadgroup, arena: arena
                )
                encoder.setComputePipelineState(swigluPipeline)
                encoder.setBuffer(gateUpOut, offset: 0, index: 0)
                encoder.setBuffer(intermediateOut, offset: 0, index: 1)
                encoder.setBuffer(intermediateConstant, offset: 0, index: 2)
                encoder.setBuffer(capConstant, offset: 0, index: 3)
                encoder.setBuffer(capConstant, offset: 0, index: 4)
                encoder.dispatchThreads(
                    MTLSize(width: intermediate, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                )
                Inkling2SlotProjection.encode(
                    pipeline: pipeline, encoder: encoder,
                    slot: slotBuffer, slotBaseOffset: expert * slotBytes,
                    address: address, isGateUp: false,
                    input: intermediateOut, output: downOut,
                    rows: hidden, logicalColumns: intermediate,
                    layout: .nvfp4, outerScale: outerScale,
                    threadgroup: threadgroup, arena: arena
                )
                encoder.setComputePipelineState(accumulatePipeline)
                encoder.setBuffer(accumulator, offset: 0, index: 0)
                encoder.setBuffer(downOut, offset: 0, index: 1)
                // The fold's weight is a `constant float&`: one value, and the
                // same one for both experts, because only the shapes differ here.
                encoder.setBuffer(routeWeight, offset: 0, index: 2)
                encoder.setBuffer(countConstant, offset: 0, index: 3)
                encoder.dispatchThreads(
                    MTLSize(width: hidden, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                )
            }
            encoder.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
            return read(accumulator, hidden)
        }

        let shipped = try mixture(
            shippedPipeline, threadgroup: Inkling2ExpertRowDispatch.threadgroup
        )
        let block = try mixture(blockPipeline, threadgroup: 32)
        var worst = 0.0
        for index in 0..<hidden {
            let scale = max(abs(shipped[index]), 1e-6)
            worst = max(worst, Double(abs(block[index] - shipped[index]) / scale))
        }
        print(
            "\u{1F50E} [inkling2 expert row] shipped group1 against the block body, "
                + "2 experts: worst \(String(format: "%.2e", worst)) relative"
        )
        // 1e-5: the two bodies add a row's columns in the same order over the
        // same 32 lanes and only the row-to-warp map differs, so this is the
        // reduction's own rounding rather than a tolerance the flag could move.
        XCTAssertLessThanOrEqual(
            worst, 1e-5,
            "the shipped expert row body and the block body must agree at the published slot shape"
        )
    }

    /// What the KV row staging copy costs, and whether it is its bytes, its
    /// call shape or its coldness.
    ///
    /// The walk's detail line bills `rowStaging` at 1.54 ms of `attentionState`'s
    /// 1.90 -- 74 ms of a 462 ms position -- so the copy IS that stage. The
    /// shipped form copies one row at a time out of `[[Float]]` with a vDSP
    /// move: 1,024 rows of 4 KB, twice, per visit.
    ///
    /// The same bytes are priced three ways, each WARM (one tile reused, the
    /// rows hot in cache, which is what a microbenchmark defaults to) and COLD
    /// (twenty-four tiles cycled, one per layer, which is what a position walks
    /// -- 200 MB of rows, so no tile is still resident when it comes round
    /// again). The gap between the two is the answer to "is 1.5 ms the copy or
    /// the cache", and the contiguous arm is the ceiling a visit state that held
    /// its rows in one buffer would reach.
    func testWhatTheKVRowStagingCostsAndWhetherTheCallShapeIsTheCost() throws {
        let marker = "/tmp/dynamoe_inkling2_rowstage"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("touch \(marker) to price the KV row staging copy")
        }
        let (device, _, queue) = try environment()
        let rows = 1_024, width = 1_024, tiles = 24
        let bytes = rows * width * MemoryLayout<Float>.stride

        var keyTiles = [[[Float]]]()
        var valueTiles = [[[Float]]]()
        var flatKeyTiles = [[Float]]()
        var flatValueTiles = [[Float]]()
        for tile in 0..<tiles {
            var keys = [[Float]]()
            var values = [[Float]]()
            for row in 0..<rows {
                keys.append(self.values(width, seed: tile &* 977 &+ row))
                values.append(self.values(width, seed: tile &* 131 &+ row))
            }
            keyTiles.append(keys)
            valueTiles.append(values)
            flatKeyTiles.append(keys.flatMap { $0 })
            flatValueTiles.append(values.flatMap { $0 })
        }

        let keys = try XCTUnwrap(device.makeBuffer(length: bytes, options: .storageModeShared))
        let values = try XCTUnwrap(device.makeBuffer(length: bytes, options: .storageModeShared))
        let keyPointer = keys.contents().bindMemory(to: Float.self, capacity: rows * width)
        let valuePointer = values.contents().bindMemory(to: Float.self, capacity: rows * width)

        /// Best of `rounds` copies over `tileCount` tiles, host-timed.
        func best(
            _ label: String, tileCount: Int, rounds: Int,
            _ copy: (Int) -> Void
        ) -> Double {
            var best = Double.greatestFiniteMagnitude
            for round in 0..<rounds {
                let began = DispatchTime.now().uptimeNanoseconds
                for tile in 0..<tileCount { copy(tile) }
                let millis = Double(DispatchTime.now().uptimeNanoseconds - began)
                    / 1_000_000 / Double(tileCount)
                if round > 0 { best = min(best, millis) }
            }
            print(
                "\u{1F4CA} [inkling2 row stage] \(label): "
                    + "\(String(format: "%.3f", best)) ms, "
                    + "\(String(format: "%.1f", 2 * Double(bytes) / (best / 1_000) / 1e9)) GB/s"
            )
            return best
        }

        func vdsp(_ tile: Int) {
            let keyRows = keyTiles[tile], valueRows = valueTiles[tile]
            for row in 0..<rows {
                keyRows[row].withUnsafeBufferPointer { source in
                    vDSP_mmov(
                        source.baseAddress!, keyPointer + row * width,
                        vDSP_Length(width), 1, vDSP_Length(width), vDSP_Length(width)
                    )
                }
                valueRows[row].withUnsafeBufferPointer { source in
                    vDSP_mmov(
                        source.baseAddress!, valuePointer + row * width,
                        vDSP_Length(width), 1, vDSP_Length(width), vDSP_Length(width)
                    )
                }
            }
        }
        func rowMemcpy(_ tile: Int) {
            let keyRows = keyTiles[tile], valueRows = valueTiles[tile]
            for row in 0..<rows {
                keyRows[row].withUnsafeBytes { source in
                    memcpy(keyPointer + row * width, source.baseAddress!, width * 4)
                }
                valueRows[row].withUnsafeBytes { source in
                    memcpy(valuePointer + row * width, source.baseAddress!, width * 4)
                }
            }
        }
        func contiguous(_ tile: Int) {
            flatKeyTiles[tile].withUnsafeBytes { source in
                memcpy(keyPointer, source.baseAddress!, bytes)
            }
            flatValueTiles[tile].withUnsafeBytes { source in
                memcpy(valuePointer, source.baseAddress!, bytes)
            }
        }

        let warmVDSP = best("per row, vDSP move, warm", tileCount: 1, rounds: 30, vdsp)
        let warmMemcpy = best("per row, memcpy, warm", tileCount: 1, rounds: 30, rowMemcpy)
        let warmContiguous = best("one contiguous move, warm", tileCount: 1, rounds: 30, contiguous)
        let coldVDSP = best("per row, vDSP move, cold", tileCount: tiles, rounds: 5, vdsp)
        let coldMemcpy = best("per row, memcpy, cold", tileCount: tiles, rounds: 5, rowMemcpy)
        let coldContiguous = best("one contiguous move, cold", tileCount: tiles, rounds: 5, contiguous)

        print(
            "\u{1F4CA} [inkling2 row stage] per row costs "
                + String(format: "%.1fx", coldVDSP / warmVDSP) + " more when cold; "
                + "memcpy per row is " + String(format: "%.2fx", coldVDSP / coldMemcpy)
                + " the shipped call, one contiguous move "
                + String(format: "%.2fx", coldVDSP / coldContiguous)
        )
    }

    /// Whether holding four output rows per warp pays for the activation loads
    /// it saves, priced at the published slot shape on the same eight-expert
    /// mixture the forward pass encodes.
    ///
    /// Slice 35 established that the expert row was LOAD-ISSUE bound, not
    /// decode or traffic bound, and left one lever unpriced: one threadgroup per
    /// output row re-reads the whole activation row per row, so a 2,304-column
    /// projection reads 21 MB of activations against 3 MB of weights. A group
    /// kernel hoists the activation block above the row loop, turning six loads
    /// per block per row into `2 + 4 / ROWS`.
    ///
    /// The control is the shipped block kernel at its shipped width, so every
    /// arm is a comparison against what the visit actually pays. The parity
    /// assertion is what makes an arm a real number: a group that read the
    /// wrong activation block would be fast and wrong.
    func testWhatTheMixturePaysForReReadingItsActivationRows() throws {
        let marker = "/tmp/dynamoe_inkling2_mixture_rows"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("touch \(marker) to price a multi-row expert kernel")
        }
        let (device, library, queue) = try environment()
        let hidden = 2_304, intermediate = 1_152, mixture = 8

        let geometry = try XCTUnwrap(Inkling2ExpertSlotGeometry.make(
            gateUpRows: 2 * intermediate, gateUpRowStride: hidden / 2,
            gateUpScaleRowStride: hidden / 16,
            downRows: hidden, downRowStride: intermediate / 2,
            downScaleRowStride: intermediate / 16
        ))
        let address = geometry.slotAddress
        let slotBytes = geometry.slotBytes

        let slotBuffer = try XCTUnwrap(
            device.makeBuffer(length: mixture * slotBytes, options: .storageModeShared)
        )
        let slotBytesPointer = slotBuffer.contents()
            .bindMemory(to: UInt8.self, capacity: mixture * slotBytes)
        for index in 0..<(mixture * slotBytes) {
            let inSlot = index % slotBytes
            let isScale = (inSlot >= geometry.gateUpScaleOffset && inSlot < geometry.downWeightOffset)
                || inSlot >= geometry.downScaleOffset
            slotBytesPointer[index] = isScale
                ? UInt8(56 + (index &* 7) % 5)
                : UInt8(1 + (index &* 37) % 0x7E)
        }

        let swigluPipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_softcapped_swiglu_interleaved_f32"))
        ))
        let accumulatePipeline = try XCTUnwrap(try device.makeComputePipelineState(
            function: XCTUnwrap(library.makeFunction(name: "inkling_weighted_accumulate_f32"))
        ))

        let input = try buffer(device, values(hidden, seed: 41))
        let gateUpOut = try buffer(device, [Float](repeating: 0, count: 2 * intermediate))
        let intermediateOut = try buffer(device, [Float](repeating: 0, count: intermediate))
        let downOut = try buffer(device, [Float](repeating: 0, count: hidden))
        let accumulator = try buffer(device, [Float](repeating: 0, count: hidden))
        let intermediateConstant = try buffer(device, [UInt32(intermediate)])
        let gateCapConstant = try buffer(device, [Float(30)])
        let upCapConstant = try buffer(device, [Float(30)])
        let routeWeight = try buffer(device, [Float(0.125)])
        let countConstant = try buffer(device, [UInt32(hidden)])
        let outerScale: Float = 0.05

        func mixtureArm(
            _ label: String, pipeline: MTLComputePipelineState, rowsPerGroup: Int,
            rounds: Int
        ) throws -> (millis: Double, output: [Float]) {
            let arena = Inkling2ScalarArena(device: device)
            var best = Double.greatestFiniteMagnitude
            var result: [Float] = []
            for round in 0..<rounds {
                let accumulatorPointer = accumulator.contents()
                    .bindMemory(to: Float.self, capacity: hidden)
                for index in 0..<hidden { accumulatorPointer[index] = 0 }
                let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                for expert in 0..<mixture {
                    let base = expert * slotBytes
                    Inkling2SlotProjection.encode(
                        pipeline: pipeline, encoder: encoder,
                        slot: slotBuffer, slotBaseOffset: base,
                        address: address, isGateUp: true,
                        input: input, output: gateUpOut,
                        rows: 2 * intermediate, logicalColumns: hidden,
                        layout: .nvfp4, outerScale: outerScale,
                        rowsPerGroup: rowsPerGroup, arena: arena
                    )
                    encoder.setComputePipelineState(swigluPipeline)
                    encoder.setBuffer(gateUpOut, offset: 0, index: 0)
                    encoder.setBuffer(intermediateOut, offset: 0, index: 1)
                    encoder.setBuffer(intermediateConstant, offset: 0, index: 2)
                    encoder.setBuffer(gateCapConstant, offset: 0, index: 3)
                    encoder.setBuffer(upCapConstant, offset: 0, index: 4)
                    encoder.dispatchThreads(
                        MTLSize(width: intermediate, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                    )
                    Inkling2SlotProjection.encode(
                        pipeline: pipeline, encoder: encoder,
                        slot: slotBuffer, slotBaseOffset: base,
                        address: address, isGateUp: false,
                        input: intermediateOut, output: downOut,
                        rows: hidden, logicalColumns: intermediate,
                        layout: .nvfp4, outerScale: outerScale,
                        rowsPerGroup: rowsPerGroup, arena: arena
                    )
                    encoder.setComputePipelineState(accumulatePipeline)
                    encoder.setBuffer(accumulator, offset: 0, index: 0)
                    encoder.setBuffer(downOut, offset: 0, index: 1)
                    encoder.setBuffer(routeWeight, offset: 0, index: 2)
                    encoder.setBuffer(countConstant, offset: 0, index: 3)
                    encoder.dispatchThreads(
                        MTLSize(width: hidden, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                    )
                }
                encoder.endEncoding()
                let began = DispatchTime.now().uptimeNanoseconds
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                if let error = commandBuffer.error { throw error }
                let cpu = Double(DispatchTime.now().uptimeNanoseconds - began) / 1_000_000
                let deviceMillis = commandBuffer.gpuEndTime > commandBuffer.gpuStartTime
                    ? (commandBuffer.gpuEndTime - commandBuffer.gpuStartTime) * 1_000 : cpu
                if round > 0 { best = min(best, deviceMillis) }
                result = read(accumulator, hidden)
                arena.clear()
            }
            return (best, result)
        }

        /// One arm per kernel, each with the row count its pipeline reads. The
        /// block kernel is the dispatch this slice replaced, so it is the arm
        /// every other row is measured against.
        var specs: [(String, String, Int)] = [
            ("block", "inkling_expert_row_block_f32", 1)
        ]
        // Every width arm holds arithmetic FIXED at the rounded rule this table
        // was measured under: slice 66 made the round-free form production, so
        // the width-1 family name is no longer this probe's control and asking
        // for it would mix two rules into one comparison.
        for rowsPerGroup in [1, 2, 4, 8] {
            specs.append((
                "group \(rowsPerGroup)",
                try XCTUnwrap(rowsPerGroup == 1
                    ? Inkling2ExpertRowDispatch.roundedKernelName
                    : Inkling2ExpertRowDispatch.groupKernelName(rowsPerGroup: rowsPerGroup)),
                rowsPerGroup
            ))
        }
        // The round dropped: the arm that prices the per-value step. It was a
        // control when this table was taken and it is what SHIPS as of slice 66,
        // which is why the arm now asks production for its name.
        specs.append(("no round", Inkling2ExpertRowDispatch.kernelName, 1))

        // INTERLEAVED on purpose. Three runs of the arms in card order landed
        // the same kernel at 1.32, 1.96 and 2.18 ms, and the arms that ran
        // later were consistently the faster ones -- clock ramp, not the
        // kernels. Every pass now walks every arm, and an arm keeps its best
        // across passes, so all of them see the same states.
        var pipelines: [(String, Int, MTLComputePipelineState)] = []
        for (label, kernelName, rowsPerGroup) in specs {
            pipelines.append((label, rowsPerGroup, try XCTUnwrap(
                try device.makeComputePipelineState(
                    function: XCTUnwrap(library.makeFunction(name: kernelName))
                )
            )))
        }
        var bests = [String: Double]()
        var outputs = [String: [Float]]()
        for _ in 0..<3 {
            for (label, rowsPerGroup, pipeline) in pipelines {
                let (millis, output) = try mixtureArm(
                    label, pipeline: pipeline, rowsPerGroup: rowsPerGroup, rounds: 8
                )
                bests[label] = min(bests[label] ?? .greatestFiniteMagnitude, millis)
                outputs[label] = output
            }
        }
        let arms: [(String, Double, [Float])] = specs.map {
            ($0.0, bests[$0.0] ?? .greatestFiniteMagnitude, outputs[$0.0] ?? [])
        }

        let bytes = Double(mixture * slotBytes)
        let reference = try XCTUnwrap(arms.first)
        print("📊 [inkling2 mixture rows] \(bytes / 1e6) MB of slots per mixture")
        for (label, millis, output) in arms {
            var worst = 0.0
            for index in 0..<hidden {
                let scale = max(abs(reference.2[index]), 1e-6)
                worst = max(worst, Double(abs(output[index] - reference.2[index]) / scale))
            }
            print(
                "📊 [inkling2 mixture rows] \(label): "
                    + "\(String(format: "%.3f", millis)) ms, "
                    + "\(String(format: "%.1f", bytes / (millis / 1_000) / 1e9)) GB/s, "
                    + "worst relative vs control \(String(format: "%.2e", worst))"
            )
        }

        // A group only changes which rows share a threadgroup and where the
        // activation load happens, so it must not move a value: a group that
        // read its neighbour's activation block would still be a number. The
        // rounding control is exempt on purpose -- dropping a required step is
        // the whole point of it, and its number is a cost, not a result.
        for (label, _, output) in arms where label != reference.0 && label != "no round" {
            for index in 0..<hidden {
                let expected = reference.2[index]
                let scale = max(abs(expected), 1e-6)
                XCTAssertLessThanOrEqual(
                    Double(abs(output[index] - expected) / scale), 1e-5,
                    "\(label) column \(index)"
                )
            }
        }
    }

    /// What the mixture's ten milliseconds a position is made of, at the
    /// published slot shape, and whether the sibling port's rate is reachable
    /// here at all.
    ///
    /// The mixture is the largest stage of a decoded position -- 10.8 ms of
    /// 28.3, 45% of the device window -- and it has never been attributed below
    /// that. Slice 37 priced ONE step inside it (the per-value BF16 round, from
    /// 1.005 to 0.728 ms on its own harness) and left the rest open in as many
    /// words. Two tables answer two different questions.
    ///
    /// TABLE 1 is an ablation ladder on the port's dispatch: the plan-routes
    /// kernel, four launches a visit, every arm reading the same slot bytes with
    /// the same lane map and the same `simd_sum`. One per-value step comes out
    /// at a time -- the rounded control (per-value scale and round, which is what
    /// shipped until slice 66), the round gone (which is what ships now),
    /// the round AND the per-value multiply gone (the scale hoisted to the
    /// block's dot, which is the shape the DeepSeek port uses), and two blocks
    /// sharing one scale byte (the scale LOAD density, which is what a per-16
    /// grid costs against a per-32 one).
    ///
    /// TABLE 2 is the cross-port control, which is why the slice exists. The
    /// DeepSeek port's MXFP4 mixture runs at 352 GB/s on this same machine
    /// against 159-174 here, and "2.2x on a sibling kernel" is a lever only if
    /// that kernel moves the same number of VALUES at the same geometry faster.
    /// The twin is the same logical expert quantized the DeepSeek way -- packed
    /// E2M1, one E8M0 byte per thirty-two -- run through the pair the 352 GB/s
    /// was measured on, and checked against a host rule before it is believed.
    ///
    /// Both tables time a WINDOW: `passes` whole visits inside ONE command
    /// buffer, divided by `passes`. A per-command-buffer timing of a 0.2 ms
    /// mixture measures the commit pickup, which is exactly how slice 37's
    /// 1.005 ms came out 4.5x the live per-visit cost. Each arm also pays a
    /// calibration arm of the same dispatch count at 32 rows so the launch cost
    /// can be taken off.
    /// What the two rails a chunk driver still runs PER POSITION cost IN PLACE.
    ///
    /// Slice 69's driver batches five phases and leaves two rails per position on
    /// the judgement that batching them "would cost more in offsets than it
    /// saves". Nothing had ever priced that judgement, and an isolated window
    /// cannot: a small dispatch alone costs 7-9 us of device window (slice 47)
    /// against 1.0-1.4 us inside a visit (slice 53), so the same rail measured
    /// outside the graph comes out 5-16x larger than it is.
    ///
    /// This case measures it where it runs. `repeatsChunkRails` re-encodes a rail
    /// K extra times inside every chunk visit, and the slope of the prefill's
    /// wall over K IS the rail's cost per position -- no visit arithmetic, no
    /// arena install between arms, one runtime throughout. It works because both
    /// rails are arithmetically idempotent (the gates refill `attnReads` from the
    /// stack before reading it; the relative/sink pair re-derives both from the
    /// normed input), and the case ASSERTS that rather than trusting it: every
    /// arm must produce the control's logits value for value.
    ///
    /// Three masks, so the shape of the answer is not confounded:
    ///
    ///   * bit 0 -- the relative/sink projections (`attn.wr_du` 384x2304, the l2
    ///     clip, `attn.attn_sink_proj` 24x2304), three dispatches a position and
    ///     1.88 MB of BF16 at all 48 visits;
    ///   * bit 1 -- the three controller gates and the three input norms, nine
    ///     dispatches a position and 3.54 MB, at the 39 visits the loop core
    ///     carries;
    ///   * bit 2 -- the launch floor, twelve trivial dispatches, so a dispatch
    ///     count has a measured price at this cache state too.
    ///
    /// A fourth arm repeats NOTHING (mask 0, K = 1): it is the control that says
    /// the knob itself costs nothing, so a slope is the rail and not the harness.
    ///
    /// Opt-in behind `/tmp/dynamoe_inkling2_chunk_rails` (~2 min at `-O`).
    func testWhatTheChunksRemainingRailsCostInPlace() throws {
        let marker = "/tmp/dynamoe_inkling2_chunk_rails"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("opt-in: touch \(marker) (the chunk's remaining rails)")
        }
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let prompt = try Inkling2Prompt().render(
            turns: [
                .system("You are a helpful assistant."),
                .user([.text("Name the capital of France, then the capital of Japan.")])
            ],
            effort: 0, tools: []
        )
        let promptIds = try tokenizer.encode(text: prompt).map { Int($0) }
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let (device, library, queue) = try environment()
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        var stream = promptIds
        while stream.count < 64 { stream.append(contentsOf: promptIds) }
        let positions = 32
        let ids = Array(stream.prefix(positions))

        // ONE runtime and ONE arena for every arm: the slope is a delta inside a
        // process at a fixed cache state, which is the opposite of the chunk
        // price's design (that one rotates fresh arenas because it compares two
        // LAYOUTS). Nothing here installs an arena twice.
        let forward = try Inkling2CPUForward(config: config, weights: source)
        let weights = try Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let metal = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: weights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: 2_048
        )
        let line = try inkling2InstallExpertArenas(
            executor: metal, weights: weights, summary: summary, snapshot: snapshot,
            config: config, catalog: catalog, positions: 2_048
        )
        XCTAssertFalse(line.contains("no arena"), line)
        defer { metal.removeExpertArena() }
        forward.positionsRunner = { embeddings, blockPositions, wants in
            try metal.runPositions(
                embeddings: embeddings, positions: blockPositions,
                workspace: workspace, storage: .float32, wantsOutput: wants
            )
        }
        forward.headRunner = {
            try metal.headLogits(hidden: $0, workspace: workspace)
        }
        let previous = Inkling2MetalForward.batchesPrefillProjections
        // The rails are BATCHED as of this slice, and this case prices what they
        // cost per position, so it runs the per-position form on purpose: a
        // repeated `encodeAttentionGates` is only idempotent when the reads it
        // gates are refilled first, which is what `encodeAttentionInputs` does
        // and what the seam off keeps.
        let previousRelative = Inkling2MetalForward.batchesChunkRelativeSink
        let previousGates = Inkling2MetalForward.batchesChunkGates
        Inkling2MetalForward.batchesPrefillProjections = true
        Inkling2MetalForward.batchesChunkRelativeSink = false
        Inkling2MetalForward.batchesChunkGates = false
        defer {
            Inkling2MetalForward.batchesPrefillProjections = previous
            Inkling2MetalForward.batchesChunkRelativeSink = previousRelative
            Inkling2MetalForward.batchesChunkGates = previousGates
            metal.repeatsChunkRails = 0
            metal.repeatsChunkRailMask = 0
        }

        struct Arm: Hashable {
            let mask: Int
            let repeats: Int
            var name: String {
                switch (mask, repeats) {
                case (0, 0): return "control"
                case (0, _): return "control x\(repeats)"
                case (1, _): return "relative x\(repeats)"
                case (2, _): return "gates x\(repeats)"
                default: return "floor x\(repeats)"
                }
            }
        }
        let arms: [Arm] = [
            Arm(mask: 0, repeats: 0),
            Arm(mask: 0, repeats: 1),
            Arm(mask: 1, repeats: 1), Arm(mask: 1, repeats: 2), Arm(mask: 1, repeats: 3),
            Arm(mask: 2, repeats: 1), Arm(mask: 2, repeats: 2), Arm(mask: 2, repeats: 3),
            Arm(mask: 4, repeats: 1), Arm(mask: 4, repeats: 2), Arm(mask: 4, repeats: 3),
        ]

        func time(_ arm: Arm) throws -> (milliseconds: Double, logits: [Float]) {
            // Every arm starts from an EMPTY sequence: a prefill appends 32 rows
            // to every visit's ring, so a second run without this reads 64 rows
            // where the first read 32 and the arms would differ by the ring's
            // depth rather than by the knob.
            forward.reset()
            metal.repeatsChunkRails = arm.repeats
            metal.repeatsChunkRailMask = arm.mask
            let began = DispatchTime.now().uptimeNanoseconds
            let logits = try forward.forwardPrefill(tokenIds: ids, startingAt: 0)
            let ended = DispatchTime.now().uptimeNanoseconds
            return (Double(ended - began) / 1e6, logits)
        }

        // The idempotence gate: every arm must answer exactly what the control
        // does, or the slope is measuring a different graph.
        let control = try time(arms[0])
        var walls: [Arm: Double] = [arms[0]: control.milliseconds]
        for arm in arms.dropFirst() {
            let measured = try time(arm)
            var moved = 0
            var worst: Float = 0
            var firstDivergence = -1
            for index in 0..<min(control.logits.count, measured.logits.count) {
                let delta = abs(control.logits[index] - measured.logits[index])
                if delta != 0 {
                    moved += 1
                    if firstDivergence < 0 { firstDivergence = index }
                    worst = max(worst, delta)
                }
            }
            XCTAssertEqual(
                moved, 0,
                "\(arm.name) moved \(moved) of \(control.logits.count) logits "
                    + "(worst \(worst) at \(firstDivergence)): the repetition is not idempotent"
            )
            walls[arm] = measured.milliseconds
        }
        print("\u{1F50E} [inkling2 rails] every arm reproduced the control's logits exactly")

        let rounds = 3
        var samples: [Arm: [Double]] = [:]
        for arm in arms { samples[arm] = [walls[arm]!] }
        for round in 0..<rounds {
            for offset in 0..<arms.count {
                let arm = arms[(offset + round) % arms.count]
                samples[arm, default: []].append(try time(arm).milliseconds)
            }
        }
        // The median of the rounds, so a round that met a squeezed machine is
        // dropped by the statistic rather than by picking a favourite.
        func median(_ arm: Arm) -> Double {
            let sorted = samples[arm]!.sorted()
            return sorted[sorted.count / 2] / Double(positions)
        }

        // The least-squares slope over K, which is the rail's cost a position.
        func slope(mask: Int, count: Int) -> Double {
            let points = [(0.0, median(arms[0]))]
                + (1...count).map { (Double($0), median(Arm(mask: mask, repeats: $0))) }
            let meanX = points.map(\.0).reduce(0, +) / Double(points.count)
            let meanY = points.map(\.1).reduce(0, +) / Double(points.count)
            let numerator = points.map { ($0.0 - meanX) * ($0.1 - meanY) }.reduce(0, +)
            let denominator = points.map { ($0.0 - meanX) * ($0.0 - meanX) }.reduce(0, +)
            return denominator > 0 ? numerator / denominator : 0
        }

        for arm in arms {
            print(String(
                format: "\u{1F50E} [inkling2 rails] %@: %.2f ms a position (median of %d)",
                arm.name, median(arm), rounds + 1
            ))
        }
        let controlRepeat = median(arms[1]) - median(arms[0])
        let floorSlope = slope(mask: 4, count: 3)
        let relativeSlope = slope(mask: 1, count: 3)
        let gateSlope = slope(mask: 2, count: 3)
        // What each rail runs at, and against what: a chunked prefill position is
        // 17.3 ms (23.45-23.63 ms walked, 1.30-1.38x shipped).
        let chunkedPosition = 17.3
        print(String(
            format: "\u{1F50E} [inkling2 rails] the control repeat costs %+.3f ms (the knob "
                + "itself, and it must be ~0), the launch floor is %.4f ms a position for "
                + "twelve dispatches a visit -- %.2f us a dispatch",
            controlRepeat, floorSlope, floorSlope / (48 * 12) * 1_000
        ))
        print(String(
            format: "\u{1F50E} [inkling2 rails] IN PLACE: the relative/sink rail is %.3f ms a "
                + "position (%.1f%% of a chunked one, 144 dispatches, 90 MB), the controller "
                + "gates %.3f ms (%.1f%%, 351 dispatches, 138 MB), together %.3f ms (%.1f%%)",
            relativeSlope, relativeSlope / chunkedPosition * 100,
            gateSlope, gateSlope / chunkedPosition * 100,
            relativeSlope + gateSlope, (relativeSlope + gateSlope) / chunkedPosition * 100
        ))
        // The batched forms remove weight re-reads, not work: rail A drops 14 of
        // its 24 dispatches per eight positions and reads 7/8 fewer bytes, rail B
        // keeps its dispatch count and reads 7/8 fewer. So the rail's own cost is
        // the ceiling on what batching can return, and the printed share is the
        // number a build has to be worth.
        XCTAssertGreaterThan(
            relativeSlope + gateSlope, 0,
            "the rails have to cost something for a build to be worth pricing"
        )
        XCTAssertLessThan(
            abs(controlRepeat), max(0.2, abs(relativeSlope + gateSlope)),
            "the knob itself must be cheaper than the rails it repeats"
        )
        withExtendedLifetime(engine) {}
    }

    /// What batching the two chunk rails is worth IN PLACE.
    ///
    /// The price case above says what the rails COST per position; this one
    /// says what the batch returns. Same runtime, same 32-token prompt, same
    /// arena: only `batchesChunkRelativeSink` and `batchesChunkGates` move, so
    /// the difference is the rails and nothing else -- no arena install, no
    /// second workspace, no rotation of anything but the arm ORDER.
    ///
    /// Every arm's logits are checked against the all-off control before the
    /// wall is quoted, so a form that reads the wrong slot is not a number:
    /// the batched gate normalizes into a joined slot with an unweighted norm
    /// and projects it with `bf16_gemv_rows8`, which is a different reduction
    /// order and must still land inside the port's 1e-5 bar.
    ///
    /// Opt-in behind `/tmp/dynamoe_inkling2_chunk_rails` (~1 min at `-O`).
    func testWhatBatchingTheChunksRailsIsWorthInPlace() throws {
        let marker = "/tmp/dynamoe_inkling2_chunk_rails"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("opt-in: touch \(marker) (the chunk's remaining rails)")
        }
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let prompt = try Inkling2Prompt().render(
            turns: [
                .system("You are a helpful assistant."),
                .user([.text("Name the capital of France, then the capital of Japan.")])
            ],
            effort: 0, tools: []
        )
        let promptIds = try tokenizer.encode(text: prompt).map { Int($0) }
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let (device, library, queue) = try environment()
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        var stream = promptIds
        while stream.count < 64 { stream.append(contentsOf: promptIds) }
        let positions = 32
        let ids = Array(stream.prefix(positions))

        let forward = try Inkling2CPUForward(config: config, weights: source)
        let weights = try Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let metal = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: weights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: 2_048
        )
        let line = try inkling2InstallExpertArenas(
            executor: metal, weights: weights, summary: summary, snapshot: snapshot,
            config: config, catalog: catalog, positions: 2_048
        )
        XCTAssertFalse(line.contains("no arena"), line)
        defer { metal.removeExpertArena() }
        forward.positionsRunner = { embeddings, blockPositions, wants in
            try metal.runPositions(
                embeddings: embeddings, positions: blockPositions,
                workspace: workspace, storage: .float32, wantsOutput: wants
            )
        }
        forward.headRunner = {
            try metal.headLogits(hidden: $0, workspace: workspace)
        }
        let previousChunk = Inkling2MetalForward.batchesPrefillProjections
        let previousRelative = Inkling2MetalForward.batchesChunkRelativeSink
        let previousGates = Inkling2MetalForward.batchesChunkGates
        Inkling2MetalForward.batchesPrefillProjections = true
        defer {
            Inkling2MetalForward.batchesPrefillProjections = previousChunk
            Inkling2MetalForward.batchesChunkRelativeSink = previousRelative
            Inkling2MetalForward.batchesChunkGates = previousGates
        }

        struct Arm: Hashable {
            let relative: Bool
            let gates: Bool
            var name: String {
                switch (relative, gates) {
                case (false, false): return "both off"
                case (true, false): return "relative only"
                case (false, true): return "gates only"
                default: return "both on"
                }
            }
        }
        let arms = [
            Arm(relative: false, gates: false), Arm(relative: true, gates: false),
            Arm(relative: false, gates: true), Arm(relative: true, gates: true),
        ]

        func time(_ arm: Arm) throws -> (milliseconds: Double, logits: [Float]) {
            forward.reset()
            Inkling2MetalForward.batchesChunkRelativeSink = arm.relative
            Inkling2MetalForward.batchesChunkGates = arm.gates
            let began = DispatchTime.now().uptimeNanoseconds
            let logits = try forward.forwardPrefill(tokenIds: ids, startingAt: 0)
            let ended = DispatchTime.now().uptimeNanoseconds
            return (Double(ended - began) / 1e6, logits)
        }

        let control = try time(arms[0])
        let repeatControl = try time(arms[0])
        var repeatWorst: Float = 0
        for index in 0..<min(control.logits.count, repeatControl.logits.count) {
            repeatWorst = max(repeatWorst, abs(control.logits[index] - repeatControl.logits[index]))
        }
        print(String(
            format: "\u{1F50E} [inkling2 rails] a repeated control drifts %.2e absolute "
                + "(the harness itself)",
            repeatWorst
        ))
        XCTAssertEqual(repeatWorst, 0, "two identical arms have to answer identically")
        var walls: [Arm: Double] = [arms[0]: control.milliseconds]
        for arm in arms.dropFirst() {
            let measured = try time(arm)
            var worst: Float = 0
            for index in 0..<min(control.logits.count, measured.logits.count) {
                worst = max(worst, abs(control.logits[index] - measured.logits[index]))
            }
            let scale = control.logits.map { abs($0) }.max() ?? 1
            let relative = scale > 0 ? Double(worst / scale) : Double(worst)
            print(String(
                format: "\u{1F50E} [inkling2 rails] %@: worst logit drift %.2e relative",
                arm.name, relative
            ))
            XCTAssertLessThan(
                relative, 1e-5,
                "\(arm.name) has to answer the control's logits: the batched gate is a "
                    + "different reduction order, not a different rule"
            )
            walls[arm] = measured.milliseconds
        }

        let rounds = 4
        var samples: [Arm: [Double]] = [:]
        for arm in arms { samples[arm] = [walls[arm]!] }
        for round in 0..<rounds {
            for offset in 0..<arms.count {
                let arm = arms[(offset + round) % arms.count]
                samples[arm, default: []].append(try time(arm).milliseconds)
            }
        }
        func median(_ arm: Arm) -> Double {
            let sorted = samples[arm]!.sorted()
            return sorted[sorted.count / 2] / Double(positions)
        }
        for arm in arms {
            print(String(
                format: "\u{1F50E} [inkling2 rails] %@: %.2f ms a position (median of %d)",
                arm.name, median(arm), rounds + 1
            ))
        }
        let off = median(arms[0])
        let bothOn = median(arms[3])
        // The price case measured these rails at 0.366 and 3.550 ms of a 17.3 ms
        // position. What the batch RETURNS is the ratio below, and the TTFT it
        // implies.
        print(String(
            format: "\u{1F50E} [inkling2 rails] the batch returns: %.2f -> %.2f ms a position "
                + "(%.3fx, %.2f ms), TTFT %.1f -> %.1f s per 1,000 tokens; relative alone "
                + "%.2fx, gates alone %.2fx",
            off, bothOn, off / bothOn, off - bothOn,
            off, bothOn, off / median(arms[1]), off / median(arms[2])
        ))
        // A prompt whose length is not a multiple of eight leaves a SHORT last
        // chunk, and a short chunk takes `bf16_gemv_rows8`'s per-token sibling --
        // a different kernel with a different grid. Both forms address a slot as
        // `p * inDim`, so the two agree by construction, which is precisely the
        // kind of claim this port checks instead of trusting.
        for length in [positions - 2, positions - 1] {
            let shortIds = Array(ids.prefix(length))
            func shortArm(_ arm: Arm) throws -> [Float] {
                forward.reset()
                Inkling2MetalForward.batchesChunkRelativeSink = arm.relative
                Inkling2MetalForward.batchesChunkGates = arm.gates
                return try forward.forwardPrefill(tokenIds: shortIds, startingAt: 0)
            }
            let offLogits = try shortArm(arms[0])
            let onLogits = try shortArm(arms[3])
            var worst: Float = 0
            for index in 0..<min(offLogits.count, onLogits.count) {
                worst = max(worst, abs(offLogits[index] - onLogits[index]))
            }
            let scale = offLogits.map { abs($0) }.max() ?? 1
            let relative = scale > 0 ? Double(worst / scale) : Double(worst)
            print(String(
                format: "\u{1F50E} [inkling2 rails] %d positions (a short last chunk): "
                    + "worst logit drift %.2e relative",
                length, relative
            ))
            XCTAssertLessThan(
                relative, 1e-5,
                "a short last chunk takes the per-token projection, and it has to "
                    + "answer the per-position path"
            )
        }
        XCTAssertGreaterThan(
            off / bothOn, 1,
            "a batch that does not win in place has to be turned off, not shipped"
        )
        withExtendedLifetime(engine) {}
    }

    /// The batched controller gate against the per-position one, at the
    /// published shapes on the checkpoint's own weights (slice 74).
    ///
    /// This is the gate a second LAYOUT needs, not the gate the change was
    /// written for: `encodeBlockGates` normalizes into a joined slot with an
    /// unweighted norm and projects it with `bf16_gemv_rows8`, while
    /// `encodeAttentionGates` fuses the two norms into the rank dispatch. Same
    /// rule, different reduction order -- and one of the two writes rows at
    /// offsets the other never names, which is exactly the class of bug a
    /// driver-level A/B reports as a mystery.
    func testTheBatchedControllerGateIsThePerPositionGate() throws {
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let weights = try Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let forward = try Inkling2CPUForward(
            config: config, weights: source,
            options: Inkling2ForwardOptions(maxPositions: 8, kvStorage: .float32)
        )
        let executor = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: weights, host: forward
        )
        let slots = Inkling2ChunkScratch.slots
        let hidden = config.hiddenSize
        let rowBytes = hidden * MemoryLayout<Float>.stride
        // Two layers, because the gate's two branches are not the same shape: the
        // loop core's floor is a SLIDING layer (three reads that are one read,
        // `.attnNorm` for all three inputs) and the full layer is the one
        // `q_input_norm` exists on.
        let fullLayer = try XCTUnwrap((config.loopCoreStart..<config.loopCoreEnd).first { candidate in
            (try? weights.tensor(.qInputNorm, layer: candidate)) != nil
                && (try? weights.tensor(.controllerAttnDown, layer: candidate)) != nil
        })
        let layers = [config.loopCoreStart, fullLayer]

        var workspaces: [Inkling2DeviceWorkspace] = []
        for _ in 0..<slots {
            workspaces.append(try Inkling2DeviceWorkspace(
                device: device, config: config, stagedPositions: 1
            ))
        }
        // Every position's three reads and three messages, all different, so a
        // row written at the wrong offset cannot cancel.
        var messages: [[[Float]]] = []
        // The per-position form's apply writes `attnReads` IN PLACE, so the
        // fixture has to be put back before the second arm reads it -- a test
        // that skipped this would compare the batch against the reference's own
        // output and call a correct batch wrong.
        func fillReads() {
            for position in 0..<slots {
                let reads = workspaces[position].attnReads
                    .contents().bindMemory(to: Float.self, capacity: 3 * hidden)
                for index in 0..<(3 * hidden) {
                    reads[index] = Float(((position * 5 + index) &* 29 &+ 7) % 31 - 15) * 0.0625
                }
            }
        }
        for position in 0..<slots {
            var rows: [[Float]] = []
            for gate in 0..<3 {
                rows.append((0..<hidden).map { index in
                    Float(((position * 7 + gate * 3 + index) &* 37 &+ 11) % 23 - 11) * 0.03125
                })
            }
            messages.append(rows)
        }
        fillReads()
        let flatMessages = messages.flatMap { $0.flatMap { $0 } }
        let messageBuffer = try XCTUnwrap(device.makeBuffer(
            bytes: flatMessages,
            length: flatMessages.count * MemoryLayout<Float>.stride,
            options: .storageModeShared
        ))
        let scratch = try Inkling2ChunkScratch(device: device, config: config)
        let referenceOutputs = try (0..<3).map { _ in
            try XCTUnwrap(device.makeBuffer(
                length: slots * rowBytes, options: .storageModeShared
            ))
        }
        let batchedOutputs = try (0..<3).map { _ in
            try XCTUnwrap(device.makeBuffer(
                length: slots * rowBytes, options: .storageModeShared
            ))
        }

        func run(_ encode: (MTLComputeCommandEncoder, Inkling2ScalarArena) throws -> Void) throws {
            guard let command = queue.makeCommandBuffer(),
                  let encoder = command.makeComputeCommandEncoder() else {
                throw Inkling2ForwardError.unsupported("could not make a command buffer")
            }
            let arena = executor.scalarArena()
            do {
                try encode(encoder, arena)
            } catch {
                encoder.endEncoding()
                arena.clear()
                throw error
            }
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            if let error = command.error { throw error }
            arena.clear()
        }

        var failures = 0
        for layer in layers {
            let isFull = !config.isLocalLayer(layer)
            // The per-position form: one `encodeAttentionGates` a position, its
            // own workspace, its output at that position's slot.
            fillReads()
            try run { encoder, arena in
                for position in 0..<slots {
                    try executor.encodeAttentionGates(
                        encoder: encoder, layer: layer, isFull: isFull,
                        messages: messages[position], workspace: workspaces[position],
                        arena: arena, stagesPrivately: true,
                        slotBase: position * rowBytes,
                        slotOutputs: referenceOutputs
                    )
                }
            }
            // The batched form: one `encodeBlockGates` for the block.
            fillReads()
            try run { encoder, arena in
                try executor.encodeBlockGates(
                    encoder: encoder, layer: layer, isFull: isFull,
                    messages: messageBuffer, workspaces: workspaces,
                    joined: scratch.gateJoined, vectors: scratch.gateVectors,
                    forget: scratch.gateForget, gain: scratch.gateGain,
                    applied: scratch.gateApplied,
                    outputs: batchedOutputs, slotBase: 0, arena: arena
                )
            }
            var worstRelative: Double = 0
            for gate in 0..<3 {
                let expected = Array(UnsafeBufferPointer(
                    start: referenceOutputs[gate].contents()
                        .bindMemory(to: Float.self, capacity: slots * hidden),
                    count: slots * hidden
                ))
                let actual = Array(UnsafeBufferPointer(
                    start: batchedOutputs[gate].contents()
                        .bindMemory(to: Float.self, capacity: slots * hidden),
                    count: slots * hidden
                ))
                var scale: Float = 0
                var worst: Float = 0
                var firstDivergence = -1
                for index in 0..<(slots * hidden) {
                    scale = max(scale, abs(expected[index]))
                    let delta = abs(expected[index] - actual[index])
                    if delta > worst { worst = delta; firstDivergence = index }
                }
                let relative = scale > 0 ? Double(worst / scale) : Double(worst)
                worstRelative = max(worstRelative, relative)
                print(String(
                    format: "\u{1F50E} [inkling2 gate] layer %d (%@) gate %d: worst relative "
                        + "%.2e (at row %d, column %d)",
                    layer, isFull ? "full" : "sliding", gate, relative,
                    firstDivergence < 0 ? -1 : firstDivergence / hidden,
                    firstDivergence < 0 ? -1 : firstDivergence % hidden
                ))
            }
            if worstRelative >= 1e-5 { failures += 1 }
        }
        XCTAssertEqual(
            failures, 0,
            "the batched gate has to compute the per-position gate's own rule, on BOTH "
                + "of the gate's branches"
        )
        withExtendedLifetime(engine) {}
    }

    /// What the three controller gates cost in a DECODE walk.
    ///
    /// Slice 74 priced the same nine dispatches a visit at a chunked PREFILL
    /// position -- **3.550 ms, 20.5% of a 17.3 ms position** -- and left the
    /// decode side as an inference. A walk runs them once a visit too, so at
    /// that price they would be a fifth of a 25.65 ms decoded position, which
    /// would make them the largest single term in a token nobody had ever
    /// bucketed.
    ///
    /// It cannot be bucketed, either. The walk folds the attention half into
    /// ONE command buffer (slice 45), so `attentionFront` bills no device window
    /// at all and `attentionTail`'s window holds the Q/K/V projections, the two
    /// K/V convolutions, the attention kernel and the gates together. A window
    /// cannot be booked for a region inside a buffer, so the reading has to be a
    /// SLOPE: `repeatsVisitGateRegion` re-encodes the gate set K extra times a
    /// visit into scratch, which moves no answer, and the least-squares slope
    /// over K is what the set costs at a real visit's cache state.
    ///
    /// The floor arm repeats twelve DEPENDENT trivial dispatches the same way
    /// (each doubles the row the previous one wrote), because a gate dispatch
    /// reads the one before it and slice 56 measured a dependent launch at ~3.7
    /// us against an injected one at ~1. So the floor here is the right floor
    /// and the chunk price's 1.19 us is not.
    ///
    /// Every arm's logits are checked against the control's before any wall is
    /// quoted: a repetition that moved the graph would be a different number,
    /// and the whole point of writing scratch is that it cannot.
    ///
    /// Opt-in behind `/tmp/dynamoe_inkling2_walk_gates` (~1 min at `-O`).
    func testWhatTheControllerGatesCostInAWalk() throws {
        let marker = "/tmp/dynamoe_inkling2_walk_gates"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("opt-in: touch \(marker) (the walk's controller gates)")
        }
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let prompt = try Inkling2Prompt().render(
            turns: [
                .system("You are a helpful assistant."),
                .user([.text("Name the capital of France, then the capital of Japan.")])
            ],
            effort: 0, tools: []
        )
        let promptIds = try tokenizer.encode(text: prompt).map { Int($0) }
        var stream = promptIds
        while stream.count < 64 { stream.append(contentsOf: promptIds) }
        let positions = 12
        let ids = Array(stream.prefix(positions))

        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let (device, library, queue) = try environment()
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let forward = try Inkling2CPUForward(
            config: config, weights: source,
            options: Inkling2ForwardOptions(maxPositions: 64, kvStorage: .float32)
        )
        let weights = try Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let executor = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: weights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: 2_048
        )
        let arenaLine = try inkling2InstallExpertArenas(
            executor: executor, weights: weights, summary: summary, snapshot: snapshot,
            config: config, catalog: catalog, positions: 2_048
        )
        XCTAssertFalse(arenaLine.contains("no arena"), arenaLine)
        defer { executor.removeExpertArena() }

        // The SHIPPED walk, wired the way `CompletionEngine` wires it: the
        // position loop replaces the visit loop whenever it can run, so a probe
        // that installed only `visitRunner` would price the path production does
        // not take.
        XCTAssertTrue(
            (try? executor.canRunPositionSchedule()) == true,
            "the position loop is the shipped decode path and this probe needs it"
        )
        forward.visitRunner = { layer, pass, hidden, blockStates, messages, position in
            try executor.runVisit(
                layer: layer, pass: pass, hidden: hidden, blockStates: &blockStates,
                messages: messages, position: position, workspace: workspace
            )
        }
        forward.positionRunner = { position, embedding in
            try executor.runPosition(embedding, position: position, workspace: workspace)
        }
        forward.headRunner = { hidden in
            try executor.headLogits(hidden: hidden, workspace: workspace)
        }

        enum Rail: Int {
            case control = 0
            /// The rank-wide projection alone: three dispatches a gate visit.
            case vector = 1
            /// The apply and its input norm: six dispatches a gate visit.
            case apply = 2
            /// Both, in production order: the whole gate set, nine a visit.
            case whole = 3
            case floor = 4
        }
        struct Arm: Hashable {
            let rail: Rail
            let repeats: Int
            var name: String {
                switch (rail, repeats) {
                case (.control, 0): return "control"
                case (.control, _): return "control x\(repeats)"
                case (.vector, _): return "vector x\(repeats)"
                case (.apply, _): return "apply x\(repeats)"
                case (.whole, _): return "whole x\(repeats)"
                default: return "floor x\(repeats)"
                }
            }
        }
        let arms: [Arm] = [
            Arm(rail: .control, repeats: 0),
            Arm(rail: .control, repeats: 1),
            Arm(rail: .vector, repeats: 1), Arm(rail: .vector, repeats: 2), Arm(rail: .vector, repeats: 3),
            Arm(rail: .apply, repeats: 1), Arm(rail: .apply, repeats: 2), Arm(rail: .apply, repeats: 3),
            Arm(rail: .whole, repeats: 1), Arm(rail: .whole, repeats: 2), Arm(rail: .whole, repeats: 3),
            Arm(rail: .floor, repeats: 1), Arm(rail: .floor, repeats: 2), Arm(rail: .floor, repeats: 3),
        ]
        defer {
            executor.repeatsVisitGateRegion = 0
            executor.repeatsVisitGateRegionMask = 0
        }

        func time(_ arm: Arm) throws -> (milliseconds: Double, logits: [Float], dispatches: Int) {
            // Every arm starts from an EMPTY sequence: a walk appends a KV row to
            // every visit's ring a position, so a second run without this reads
            // twelve rows where the first read one and the arms would differ by
            // the ring's depth rather than by the knob.
            forward.reset()
            executor.repeatsVisitGateRegion = arm.repeats
            executor.repeatsVisitGateRegionMask = arm.rail.rawValue
            executor.resetDispatchCensus()
            executor.countsDispatches = true
            let began = DispatchTime.now().uptimeNanoseconds
            var logits: [Float] = []
            for (position, id) in ids.enumerated() {
                logits = try forward.forwardToken(token: UInt32(id), position: position)
            }
            let ended = DispatchTime.now().uptimeNanoseconds
            executor.countsDispatches = false
            return (
                Double(ended - began) / 1e6, logits, executor.dispatchCensus
            )
        }

        // The idempotence gate first: no wall is worth quoting from an arm that
        // answered a different graph.
        let control = try time(arms[0])
        var census: [Arm: Int] = [arms[0]: control.dispatches]
        for arm in arms.dropFirst() {
            let measured = try time(arm)
            var moved = 0
            var worst: Float = 0
            var firstDivergence = -1
            for index in 0..<min(control.logits.count, measured.logits.count) {
                let delta = abs(control.logits[index] - measured.logits[index])
                if delta != 0 {
                    moved += 1
                    if firstDivergence < 0 { firstDivergence = index }
                    worst = max(worst, delta)
                }
            }
            XCTAssertEqual(
                moved, 0,
                "\(arm.name) moved \(moved) of \(control.logits.count) logits "
                    + "(worst \(worst) at \(firstDivergence)): the repetition is not idempotent"
            )
            census[arm] = measured.dispatches
            print(String(
                format: "\u{1F50E} [inkling2 walk gates] %@: %d dispatch(es) over %d positions "
                    + "(control %d)",
                arm.name, measured.dispatches, positions, control.dispatches
            ))
        }
        print("\u{1F50E} [inkling2 walk gates] every arm reproduced the control's logits exactly")

        // The dispatch census is what proves the seam is ARMED and repeats the
        // set it claims: nine a visit for the gates, twelve for the floor. The
        // number of visits that run a gate is NOT the visit count -- the
        // schedule gives a visit its cross-pass messages only when `pass > 0`,
        // so a position runs the set on the core layers times the passes after
        // the first, 24 of its 48 visits here. That is derived, not assumed:
        // the first cut of this case hardcoded 48 and the census caught it.
        let gateVisits = (config.loopCoreEnd - config.loopCoreStart) * (config.numPasses - 1)
        let perRepeat = Double(control.dispatches) / Double(positions)
        XCTAssertEqual(
            Double(census[Arm(rail: .vector, repeats: 1)]! - control.dispatches)
                / Double(positions),
            Double(gateVisits * 3), accuracy: 0.5,
            "one extra rank-wide projection has to be three dispatches on each message-building visit"
        )
        XCTAssertEqual(
            Double(census[Arm(rail: .apply, repeats: 1)]! - control.dispatches)
                / Double(positions),
            Double(gateVisits * 6), accuracy: 0.5,
            "one extra apply-and-norm has to be six dispatches on each message-building visit"
        )
        XCTAssertEqual(
            Double(census[Arm(rail: .whole, repeats: 1)]! - control.dispatches)
                / Double(positions),
            Double(gateVisits * 9), accuracy: 0.5,
            "the two halves have to add up to the gate set's nine dispatches a visit"
        )
        XCTAssertEqual(
            Double(census[Arm(rail: .floor, repeats: 1)]! - control.dispatches)
                / Double(positions),
            Double(gateVisits * 12), accuracy: 0.5,
            "one extra floor unit has to be twelve dispatches on each message-building visit"
        )
        print(String(
            format: "\u{1F50E} [inkling2 walk gates] the shipped walk issues %.1f dispatches a "
                + "position, and the gates run on %d of its visits, so a gate set is %d "
                + "dispatches (%.1f%% of the total)",
            perRepeat, gateVisits, gateVisits * 9,
            Double(gateVisits * 9) / perRepeat * 100
        ))

        let rounds = 4
        var samples: [Arm: [Double]] = [:]
        for arm in arms { samples[arm] = [] }
        samples[arms[0]] = [control.milliseconds]
        for round in 0..<rounds {
            for offset in 0..<arms.count {
                let arm = arms[(offset + round) % arms.count]
                samples[arm, default: []].append(try time(arm).milliseconds)
            }
        }
        // The median of the rounds, so a round that met a squeezed machine is
        // dropped by the statistic rather than by picking a favourite.
        func median(_ arm: Arm) -> Double {
            let sorted = samples[arm]!.sorted()
            return sorted[sorted.count / 2] / Double(positions)
        }
        // The least-squares slope over K: the rail's cost a position.
        func slope(_ rail: Rail, count: Int) -> Double {
            let points = [(0.0, median(arms[0]))]
                + (1...count).map { (Double($0), median(Arm(rail: rail, repeats: $0))) }
            let meanX = points.map(\.0).reduce(0, +) / Double(points.count)
            let meanY = points.map(\.1).reduce(0, +) / Double(points.count)
            let numerator = points.map { ($0.0 - meanX) * ($0.1 - meanY) }.reduce(0, +)
            let denominator = points.map { ($0.0 - meanX) * ($0.0 - meanX) }.reduce(0, +)
            return denominator > 0 ? numerator / denominator : 0
        }

        for arm in arms {
            let all = samples[arm]!
            print(String(
                format: "\u{1F50E} [inkling2 walk gates] %@: %.2f ms a position "
                    + "(median of %d, spread %.2f-%.2f)",
                arm.name, median(arm), all.count, all.min()! / Double(positions),
                all.max()! / Double(positions)
            ))
        }
        let controlRepeat = median(arms[1]) - median(arms[0])
        let floorSlope = slope(.floor, count: 3)
        let vectorSlope = slope(.vector, count: 3)
        let applySlope = slope(.apply, count: 3)
        let gateSlope = slope(.whole, count: 3)
        // A decoded position is 25.65-25.66 ms on the round-free expert rule at
        // a real cache state. This walk is 12 positions deep, so its own control
        // is a SHORT-context position (~24.5 ms); the gate set does not read the
        // cache, so it is priced against the fixed point and the control both.
        let decodedPosition = 25.65
        print(String(
            format: "\u{1F50E} [inkling2 walk gates] the control repeat costs %+.3f ms (the knob "
                + "itself, and it must be ~0), the DEPENDENT launch floor is %.4f ms a position "
                + "for twelve dispatches on each of %d visits -- %.2f us a dispatch",
            controlRepeat, floorSlope, gateVisits,
            floorSlope / (Double(gateVisits) * 12) * 1_000
        ))
        let launchPerDispatch = floorSlope / (Double(gateVisits) * 12)
        print(String(
            format: "\u{1F50E} [inkling2 walk gates] IN PLACE, split: the rank-wide projection "
                + "%.3f ms (%.1f%%, 3 dispatches a gate, %.2f us a dispatch), the apply and its "
                + "norm %.3f ms (%.1f%%, 6 a gate, %.2f us a dispatch), the whole set %.3f ms "
                + "(%.1f%% of %.2f ms, %.1f%% of this walk's own %.2f ms) -- the two halves "
                + "sum to %.3f, and %.3f of that is the launch floor for 216 dispatches",
            vectorSlope, vectorSlope / decodedPosition * 100,
            vectorSlope / (Double(gateVisits) * 3) * 1_000,
            applySlope, applySlope / decodedPosition * 100,
            applySlope / (Double(gateVisits) * 6) * 1_000,
            gateSlope, gateSlope / decodedPosition * 100, decodedPosition,
            gateSlope / median(arms[0]) * 100, median(arms[0]),
            vectorSlope + applySlope, launchPerDispatch * Double(gateVisits) * 9
        ))
        // What the gate is bound by, in the units a build would attack: the
        // three BF16 controllers a gate set reads, and the rate that read runs at.
        let controllerRoles: [(down: Inkling2TensorRole, forget: Inkling2TensorRole, gain: Inkling2TensorRole)] = [
            (.controllerAttnDown, .controllerAttnForget, .controllerAttnGain),
            (.controllerKDown, .controllerKForget, .controllerKGain),
            (.controllerVDown, .controllerVForget, .controllerVGain),
        ]
        var controllerBytes = 0
        for entry in controllerRoles {
            for role in [entry.down, entry.forget, entry.gain] {
                let shape = try weights.shape(role, layer: config.loopCoreStart)
                let dtype = try weights.dtype(role, layer: config.loopCoreStart)
                let wide = dtype.uppercased().contains("BF16")
                    || dtype.uppercased().contains("BFLOAT16")
                controllerBytes += shape.reduce(1, *) * (wide ? 2 : 4)
            }
        }
        print(String(
            format: "\u{1F50E} [inkling2 walk gates] the gate set reads %.2f MB of BF16 controller "
                + "weights a visit, so %.2f MB a position in %.3f ms = %.0f GB/s -- against the "
                + "300-400 GB/s this machine's coalesced GEMVs measure",
            Double(controllerBytes) / 1_048_576,
            Double(controllerBytes * gateVisits) / 1_048_576,
            gateSlope, Double(controllerBytes * gateVisits) / (gateSlope / 1_000) / 1e9
        ))
        XCTAssertGreaterThan(
            vectorSlope, 0,
            "the projection has to cost something for the split to be worth quoting"
        )
        XCTAssertGreaterThan(
            applySlope, 0,
            "the apply has to cost something for the split to be worth quoting"
        )
        XCTAssertGreaterThan(
            gateSlope, 0,
            "the gates have to cost something for a bucket to be worth quoting"
        )
        XCTAssertLessThan(
            abs(controlRepeat), max(0.3, abs(gateSlope)),
            "the knob itself must be cheaper than the rail it repeats"
        )
        withExtendedLifetime(engine) {}
    }

    /// What the REST of the attention half costs in a decode walk.
    ///
    /// Slice 75 priced the nine controller-gate dispatches in a walk and found
    /// them small (1.512-1.525 ms, 5.9%) and bounded, which leaves the rest of
    /// the attention half as the last unnamed object in a decoded position. The
    /// pieces are the three Q/K/V projections, the two input convolutions, the
    /// three elementwise norms, the relative-states and sink projections, the
    /// attention kernel, the gate multiply and the grouped output projection.
    ///
    /// Nothing can be bucketed here for the reason slice 75 recorded: the fold
    /// (slice 45) puts them in ONE command buffer, so `attentionFront` bills no
    /// device window and `attentionTail`'s window holds all of them. Slice 53's
    /// ablation table priced six of them at a fabricated 1,024-row state and
    /// slice 63's cut priced the whole window at four positions; neither is a
    /// real walk at a real context, and the two convolutions, the three norms
    /// and the attention-state projections have never been priced at all.
    ///
    /// So the reading is a SLOPE (`repeatsVisitHalfRegion`), one piece a rail,
    /// over a repetition that re-runs the identical dispatches on values the
    /// graph has already consumed. Every arm's logits are checked against the
    /// control's before any wall is quoted, because a repetition that moved the
    /// graph would be a different number.
    ///
    /// Opt-in behind `/tmp/dynamoe_inkling2_walk_half` (~1 min at `-O`).
    func testWhatTheRestOfTheAttentionHalfCostsInAWalk() throws {
        let marker = "/tmp/dynamoe_inkling2_walk_half"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("opt-in: touch \(marker) (the walk's attention half)")
        }
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let prompt = try Inkling2Prompt().render(
            turns: [
                .system("You are a helpful assistant."),
                .user([.text("Name the capital of France, then the capital of Japan.")])
            ],
            effort: 0, tools: []
        )
        let promptIds = try tokenizer.encode(text: prompt).map { Int($0) }
        var stream = promptIds
        while stream.count < 64 { stream.append(contentsOf: promptIds) }
        let positions = 12
        let ids = Array(stream.prefix(positions))

        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let (device, library, queue) = try environment()
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        // The ring is SEEDED for the depth arm below, so the sequence has to be
        // long enough to hold a window's rows.
        let forward = try Inkling2CPUForward(
            config: config, weights: source,
            options: Inkling2ForwardOptions(
                maxPositions: config.slidingWindowSize + 8, kvStorage: .float32
            )
        )
        let weights = try Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let executor = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: weights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: 2_048
        )
        let arenaLine = try inkling2InstallExpertArenas(
            executor: executor, weights: weights, summary: summary, snapshot: snapshot,
            config: config, catalog: catalog, positions: 2_048
        )
        XCTAssertFalse(arenaLine.contains("no arena"), arenaLine)
        defer { executor.removeExpertArena() }

        XCTAssertTrue(
            (try? executor.canRunPositionSchedule()) == true,
            "the position loop is the shipped decode path and this probe needs it"
        )
        forward.visitRunner = { layer, pass, hidden, blockStates, messages, position in
            try executor.runVisit(
                layer: layer, pass: pass, hidden: hidden, blockStates: &blockStates,
                messages: messages, position: position, workspace: workspace
            )
        }
        forward.positionRunner = { position, embedding in
            try executor.runPosition(embedding, position: position, workspace: workspace)
        }
        forward.headRunner = { hidden in
            try executor.headLogits(hidden: hidden, workspace: workspace)
        }

        // The visit schedule is the denominator every dispatch count is derived
        // from, and it is NOT the layer count: the core runs `numPasses` times
        // and the taps a full layer's convolutions project are only there on the
        // layers that are not local. Slice 75's first cut hardcoded 48 and the
        // census refused it, so these come from the plan rather than from memory.
        let plan = try config.makeVisitPlan()
        let visits = plan.count
        let fullVisits = plan.filter { $0.isFullAttention }.count
        XCTAssertEqual(visits, config.executedVisitCount)
        XCTAssertGreaterThan(fullVisits, 0, "the fixture assumes both layer types run")

        enum Rail: Int {
            case control = 0
            /// The three Q/K/V projections.
            case projections = 1
            /// The two input convolutions, plus one dynamic-tap projection each
            /// on a full layer.
            case convolutions = 2
            /// The query clip, the convolved key's clip and the value head norm.
            case norms = 4
            /// The relative-states projection, its clip, and the sink projection.
            case state = 8
            /// The attention kernel's split and its combine.
            case attention = 16
            /// The output gate, its multiply and the grouped output projection.
            case output = 32
            case floor = 64

            var name: String {
                switch self {
                case .control: return "control"
                case .projections: return "projections"
                case .convolutions: return "convolutions"
                case .norms: return "norms"
                case .state: return "relativeSink"
                case .attention: return "attention"
                case .output: return "output"
                case .floor: return "floor"
                }
            }
        }
        struct Arm: Hashable {
            let rail: Rail
            let repeats: Int
            var name: String {
                repeats == 0 ? "control" : "\(rail.name) x\(repeats)"
            }
        }
        let pieces: [Rail] = [
            .projections, .convolutions, .norms, .state, .attention, .output, .floor
        ]
        var arms: [Arm] = [Arm(rail: .control, repeats: 0), Arm(rail: .control, repeats: 1)]
        for rail in pieces {
            for repeats in 1...3 { arms.append(Arm(rail: rail, repeats: repeats)) }
        }
        defer {
            executor.repeatsVisitHalfRegion = 0
            executor.repeatsVisitHalfRegionMask = 0
        }

        func time(_ arm: Arm) throws -> (milliseconds: Double, logits: [Float], dispatches: Int) {
            // Every arm starts from an EMPTY sequence: a walk appends a KV row a
            // visit a position, so a second run without this would read twelve
            // rows where the first read one and the arms would differ by the
            // ring's depth rather than by the knob.
            forward.reset()
            executor.repeatsVisitHalfRegion = arm.repeats
            executor.repeatsVisitHalfRegionMask = arm.rail.rawValue
            executor.resetDispatchCensus()
            executor.countsDispatches = true
            let began = DispatchTime.now().uptimeNanoseconds
            var logits: [Float] = []
            for (position, id) in ids.enumerated() {
                logits = try forward.forwardToken(token: UInt32(id), position: position)
            }
            let ended = DispatchTime.now().uptimeNanoseconds
            executor.countsDispatches = false
            return (Double(ended - began) / 1e6, logits, executor.dispatchCensus)
        }

        // The idempotence gate first: no wall is worth quoting from an arm that
        // answered a different graph.
        let control = try time(arms[0])
        var census: [Arm: Int] = [arms[0]: control.dispatches]
        for arm in arms.dropFirst() {
            let measured = try time(arm)
            var moved = 0
            var worst: Float = 0
            var firstDivergence = -1
            for index in 0..<min(control.logits.count, measured.logits.count) {
                let delta = abs(control.logits[index] - measured.logits[index])
                if delta != 0 {
                    moved += 1
                    if firstDivergence < 0 { firstDivergence = index }
                    worst = max(worst, delta)
                }
            }
            XCTAssertEqual(
                moved, 0,
                "\(arm.name) moved \(moved) of \(control.logits.count) logits "
                    + "(worst \(worst) at \(firstDivergence)): the repetition is not idempotent"
            )
            census[arm] = measured.dispatches
        }
        print("\u{1F50E} [inkling2 walk half] every arm reproduced the control's logits exactly")

        // The census is what proves the seam is ARMED and repeats the piece it
        // claims, on the visits that actually run it.
        let perPosition = Double(control.dispatches) / Double(positions)
        func increment(_ rail: Rail) -> Double {
            Double(census[Arm(rail: rail, repeats: 1)]! - control.dispatches)
                / Double(positions)
        }
        let expected: [(Rail, Int, String)] = [
            (.projections, 3 * visits, "three projections a visit"),
            (.convolutions, 2 * visits + 2 * fullVisits,
             "two convolutions a visit and a tap projection each on a full layer"),
            (.norms, 3 * visits, "three elementwise norms a visit"),
            (.state, 3 * visits, "a relative projection, its clip and a sink projection"),
            (.attention, 2 * visits, "the attention's split and its combine"),
            (.output, 3 * visits, "the gate, its multiply and the grouped output"),
            (.floor, 12 * visits, "twelve dispatches a floor unit"),
        ]
        for (rail, count, why) in expected {
            XCTAssertEqual(
                increment(rail), Double(count), accuracy: 0.5,
                "one extra \(rail.name) has to be \(count) dispatches a position -- \(why)"
            )
            print(String(
                format: "\u{1F50E} [inkling2 walk half] %@: +%.0f dispatch(es) a position",
                rail.name, increment(rail)
            ))
        }
        print(String(
            format: "\u{1F50E} [inkling2 walk half] the shipped walk issues %.1f dispatches a "
                + "position over %d visits (%d of them full-attention)",
            perPosition, visits, fullVisits
        ))

        let rounds = 4
        var samples: [Arm: [Double]] = [:]
        for arm in arms { samples[arm] = [] }
        samples[arms[0]] = [control.milliseconds]
        for round in 0..<rounds {
            for offset in 0..<arms.count {
                let arm = arms[(offset + round) % arms.count]
                samples[arm, default: []].append(try time(arm).milliseconds)
            }
        }
        func median(_ arm: Arm) -> Double {
            let sorted = samples[arm]!.sorted()
            return sorted[sorted.count / 2] / Double(positions)
        }
        func slope(_ rail: Rail) -> Double {
            let points = [(0.0, median(arms[0]))]
                + (1...3).map { (Double($0), median(Arm(rail: rail, repeats: $0))) }
            let meanX = points.map(\.0).reduce(0, +) / Double(points.count)
            let meanY = points.map(\.1).reduce(0, +) / Double(points.count)
            let numerator = points.map { ($0.0 - meanX) * ($0.1 - meanY) }.reduce(0, +)
            let denominator = points.map { ($0.0 - meanX) * ($0.0 - meanX) }.reduce(0, +)
            return denominator > 0 ? numerator / denominator : 0
        }

        for arm in arms {
            let all = samples[arm]!
            print(String(
                format: "\u{1F50E} [inkling2 walk half] %@: %.2f ms a position "
                    + "(median of %d, spread %.2f-%.2f)",
                arm.name, median(arm), all.count, all.min()! / Double(positions),
                all.max()! / Double(positions)
            ))
        }

        // A decoded position is 25.65-25.66 ms on the round-free expert rule at
        // a real cache state. This walk is 12 positions deep, so its own control
        // is a SHORT-context position; the pieces are quoted against the fixed
        // point and against the control both.
        let decodedPosition = 25.65
        let controlRepeat = median(arms[1]) - median(arms[0])
        let floorSlope = slope(.floor)
        let launchPerDispatch = floorSlope / (Double(visits) * 12)
        print(String(
            format: "\u{1F50E} [inkling2 walk half] the control repeat costs %+.3f ms, the "
                + "DEPENDENT launch floor is %.4f ms a position for twelve dispatches on each "
                + "of %d visits -- %.2f us a dispatch",
            controlRepeat, floorSlope, visits, launchPerDispatch * 1_000
        ))

        var total = 0.0
        for rail in pieces where rail != .floor {
            let cost = slope(rail)
            total += cost
            let dispatches = increment(rail)
            print(String(
                format: "\u{1F50E} [inkling2 walk half] %@ IN PLACE: %.4f ms a position "
                    + "(%.1f%% of %.2f), %.2f us a dispatch over %.0f dispatches",
                rail.name, cost, cost / decodedPosition * 100, decodedPosition,
                cost / dispatches * 1_000, dispatches
            ))
        }
        print(String(
            format: "\u{1F50E} [inkling2 walk half] the six priced pieces sum to %.3f ms a "
                + "position (%.1f%% of %.2f ms, %.1f%% of this walk's own %.2f ms); the gates "
                + "were 1.512-1.525 (5.9%%), so the attention half is %.3f-%.3f ms and the "
                + "floor under all of it is %.3f",
            total, total / decodedPosition * 100, decodedPosition,
            total / median(arms[0]) * 100, median(arms[0]),
            total + 1.512, total + 1.525, floorSlope
        ))

        // The FIRST extra pass is not the marginal one, and the gap is the
        // cache. A repetition runs at the END of the visit's buffer, after the
        // mixture's ~36 MB of expert traffic, so the first copy of a piece
        // re-reads weights the real pass evicted; the second and third hit. The
        // shipped graph pays the COLD form -- each visit reads its weights once,
        // with an entire visit's traffic since the last read -- so both are
        // quoted and the cold one is what the piece costs.
        var coldTotal = 0.0
        for rail in pieces where rail != .floor {
            let cold = median(Arm(rail: rail, repeats: 1)) - median(arms[0])
            coldTotal += cold
            print(String(
                format: "\u{1F50E} [inkling2 walk half] %@ COLD (first extra pass, what a "
                    + "visit pays): %.3f ms a position (%.1f%% of %.2f)",
                rail.name, cold, cold / decodedPosition * 100, decodedPosition
            ))
        }
        print(String(
            format: "\u{1F50E} [inkling2 walk half] the six pieces COLD sum to %.3f ms "
                + "(%.1f%%), the warm slope to %.3f (%.1f%%) -- so the attention half is "
                + "%.3f-%.3f ms before the gates and %.3f-%.3f with them (%.1f-%.1f%% of %.2f)",
            coldTotal, coldTotal / decodedPosition * 100,
            total, total / decodedPosition * 100,
            total, coldTotal, total + 1.512, coldTotal + 1.525,
            (total + 1.512) / decodedPosition * 100,
            (coldTotal + 1.525) / decodedPosition * 100, decodedPosition
        ))

        // The one piece that GROWS with the context, and the only one this walk
        // cannot price: twelve positions attend over at most twelve rows, while
        // the sliding ring this checkpoint actually reaches is 1,024. The ring
        // is SEEDED rather than walked -- slice 53's shape, and for its reason,
        // because a 1,040-position walk is minutes and thrashes the arena -- so
        // this is the same seam at the depth a real decode reaches.
        //
        // It is priced on the DEVICE WINDOW, not on the wall. The first cut took
        // a difference of two single-visit wall clocks and read 0.036-0.126 ms a
        // visit across four runs (a 3.5x spread), because a 0.32 ms call is
        // dominated by the commit pickup slice 48 measured at ~0.1 ms jittering.
        // The profile bills the buffer's own window, which is what slice 53's
        // 0.323 ms / 0.095 ms table is, so the two are directly comparable.
        do {
            let localLayer = try XCTUnwrap(
                (0..<config.numHiddenLayers).first { config.isLocalLayer($0) },
                "the fixture assumes the checkpoint has a sliding layer"
            )
            let state = forward.states[try forward.visitIndex(layer: localLayer, pass: 0)]
            XCTAssertFalse(state.isFullAttention)
            state.reset()
            state.attachRingFactory(executor.fp32RingFactory)
            let kvWidth = config.swaNumKeyValueHeads * config.swaHeadDim
            func row(_ seed: Int) -> [Float] {
                (0..<kvWidth).map { index in
                    Float((index &* 31 &+ seed &* 17) % 251) / 125 - 1
                }
            }
            let width = config.hiddenSize
            let queryInput = (0..<width).map { Float(($0 &* 13 &+ 61) % 97) / 97 - 0.5 }
            let keyInput = (0..<width).map { Float(($0 &* 7 &+ 62) % 89) / 89 - 0.5 }
            let valueInput = (0..<width).map { Float(($0 &* 11 &+ 63) % 83) / 83 - 0.5 }
            for index in 0..<config.slidingWindowSize {
                _ = try state.append(key: row(index), value: row(index + 5_000))
            }
            XCTAssertEqual(state.rowCount, config.slidingWindowSize)
            executor.recordsVisitTiming = true
            let profile = executor.visitProfile
            defer {
                executor.repeatsVisitHalfRegion = 0
                executor.repeatsVisitHalfRegionMask = 0
                executor.recordsVisitTiming = false
            }
            func deepPass(_ repeats: Int) throws -> (device: Double, dispatches: Int) {
                executor.repeatsVisitHalfRegion = repeats
                executor.repeatsVisitHalfRegionMask = Rail.attention.rawValue
                executor.resetDispatchCensus()
                executor.countsDispatches = true
                profile.reset()
                _ = try executor.attentionHalf(
                    layer: localLayer, state: state, queryInput: queryInput,
                    keyInput: keyInput, valueInput: valueInput,
                    position: state.committedPositions, workspace: workspace,
                    profile: profile
                )
                executor.countsDispatches = false
                return (
                    Double(profile.timing(.attentionTail).deviceNanoseconds) / 1e6,
                    executor.dispatchCensus
                )
            }
            // A discarded run first: the GPU ramps its clock over the first tens
            // of milliseconds of sub-millisecond dispatches (slice 52), and this
            // is one visit rather than a position.
            for _ in 0..<3 { _ = try deepPass(0) }
            let deepControl = try deepPass(0)
            let deepOne = try deepPass(1)
            XCTAssertEqual(
                deepOne.dispatches - deepControl.dispatches, 2,
                "one extra attention a visit is its split and its combine"
            )
            XCTAssertGreaterThan(
                deepControl.device, 0, "the window arm billed no device time"
            )
            var deepByK: [[Double]] = [[], [], [], []]
            let deepRounds = 6
            for round in 0..<deepRounds {
                // The order rotates so a drift inside a round cannot land on one K.
                for step in (0..<4).map({ ($0 + round) % 4 }) {
                    deepByK[step].append(try deepPass(step).device)
                }
            }
            func deepMedian(_ values: [Double]) -> Double {
                let sorted = values.sorted()
                return sorted.count % 2 == 1
                    ? sorted[sorted.count / 2]
                    : (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) / 2
            }
            let deepPoints = (0..<4).map { (Double($0), deepMedian(deepByK[$0])) }
            let deepMeanX = deepPoints.map(\.0).reduce(0, +) / 4
            let deepMeanY = deepPoints.map(\.1).reduce(0, +) / 4
            let deepSlope = deepPoints.map { ($0.0 - deepMeanX) * ($0.1 - deepMeanY) }.reduce(0, +)
                / deepPoints.map { ($0.0 - deepMeanX) * ($0.0 - deepMeanX) }.reduce(0, +)
            XCTAssertGreaterThan(
                deepSlope, 0,
                "the attention kernel has to cost something at the window for its price to be quoted"
            )
            XCTAssertGreaterThan(
                deepSlope, slope(.attention) / Double(visits),
                "the kernel grows with the row count, so a full ring costs more than twelve rows"
            )
            print(String(
                format: "\u{1F50E} [inkling2 walk half] at the WINDOW (%d rows) the visit's "
                    + "device window is %.3f ms (K=0..3: %@) and one extra attention is "
                    + "%.4f ms of it, so %.3f ms a position -- against %.4f a visit (%.3f a "
                    + "position) at twelve rows, which is %.2fx",
                state.rowCount, deepControl.device,
                (0..<4).map { String(format: "%.4f", deepMedian(deepByK[$0])) }
                    .joined(separator: " "),
                deepSlope, deepSlope * Double(visits),
                slope(.attention) / Double(visits), slope(.attention),
                deepSlope / (slope(.attention) / Double(visits))
            ))
            let deepWarm = total - slope(.attention) + deepSlope * Double(visits)
            let deepCold = coldTotal
                - (median(Arm(rail: .attention, repeats: 1)) - median(arms[0]))
                + deepSlope * Double(visits)
            XCTAssertGreaterThan(deepWarm, total, "a full ring cannot be cheaper than twelve rows")
            print(String(
                format: "\u{1F50E} [inkling2 walk half] with the kernel at the window the "
                    + "attention half is %.3f-%.3f ms a position (%.1f-%.1f%% of %.2f) BEFORE "
                    + "the gates, and %.3f-%.3f (%.1f-%.1f%%) with them",
                deepWarm, deepCold,
                deepWarm / decodedPosition * 100, deepCold / decodedPosition * 100,
                decodedPosition,
                deepWarm + 1.512, deepCold + 1.525,
                (deepWarm + 1.512) / decodedPosition * 100,
                (deepCold + 1.525) / decodedPosition * 100
            ))
        }

        // The rates, which is what a build would attack: each piece reads a
        // known weight volume, so its ms is a GB/s the machine can be judged on.
        let byteRoles: [(Rail, [Inkling2TensorRole])] = [
            (.projections, [.attnWqDu, .attnWkDv, .attnWvDv]),
            (.state, [.attnWrDu, .attnSinkProj]),
            (.output, [.attnGate, .attnWoUd]),
        ]
        for (rail, roles) in byteRoles {
            var bytes = 0
            for role in roles {
                let shape = try weights.shape(role, layer: config.loopCoreStart)
                let dtype = try weights.dtype(role, layer: config.loopCoreStart)
                let wide = dtype.uppercased().contains("BF16")
                    || dtype.uppercased().contains("BFLOAT16")
                bytes += shape.reduce(1, *) * (wide ? 2 : 4)
            }
            let cost = slope(rail)
            let perPositionBytes = Double(bytes * visits)
            print(String(
                format: "\u{1F50E} [inkling2 walk half] %@ reads %.2f MB a visit, %.2f MB a "
                    + "position in %.4f ms = %.0f GB/s",
                rail.name, Double(bytes) / 1_048_576,
                perPositionBytes / 1_048_576, cost,
                perPositionBytes / (cost / 1_000) / 1e9
            ))
        }

        for rail in pieces where rail != .control {
            XCTAssertGreaterThan(
                slope(rail), 0,
                "\(rail.name) has to cost something for its price to be worth quoting"
            )
        }
        XCTAssertLessThan(
            abs(controlRepeat), 0.3,
            "the knob itself must be ~0: a non-zero control repeat is drift, not a piece"
        )
        XCTAssertLessThan(
            total, median(arms[0]),
            "the pieces cannot exceed the position they are inside"
        )
        withExtendedLifetime(engine) {}
    }

    /// What a decoded position costs at a REAL context, and which figure the
    /// port's fixed point actually is.
    ///
    /// Slice 76 priced the attention kernel on a seeded 1,024-row ring, got
    /// 4.7-4.8x its twelve-row cost, then ADDED that to a twelve-position
    /// walk's own pieces and concluded the 25.65 ms fixed point was a
    /// shallow-context figure. That is arithmetic, not a measurement, and the
    /// port's own record disagrees with it: the fixed point was taken by
    /// `testTheRoundFreeMixtureKeepsTheContinuation` on a 1,032-position walk,
    /// where every sliding ring is full for 1,012 of its positions. So both
    /// depths are walked here in ONE process on the SAME token stream, with the
    /// shipped fused projections and the shipped arena, and the reading is
    /// which of them the fixed point is.
    ///
    /// It also takes three readings no probe in this port had taken: the
    /// per-position series of a real walk, so the cost's saturation point is
    /// visible rather than assumed; the same kernel at depth for a FULL layer
    /// (slice 76 priced the sliding one only), including PAST the window, which
    /// is the term a long context actually pays; and how much of the depth cost
    /// the kernel explains against how much does not.
    func testWhereADecodedPositionsBudgetGoesAtARealContext() throws {
        let marker = "/tmp/dynamoe_inkling2_deep_position"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("opt-in: touch \(marker) (a decoded position at a real context)")
        }
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        // Slice 66's own stream, so this walk's absolute is comparable to the
        // 25.65 ms fixed point it recorded rather than merely similar to it.
        let seed = try tokenizer.encode(
            text: "The quick brown fox jumps over the lazy dog, and the dog does not mind it at all."
        ).map { Int($0) }
        let window = config.slidingWindowSize
        XCTAssertEqual(window, 1_024)
        // Two windows, not one: a walk of `window + 8` is only JUST past the
        // ring, so nine of its positions are deep and the rest are a ramp. Two
        // windows give the steady state a thousand positions and put the
        // 1,032-position figure the port quotes INSIDE the arm as its prefix.
        let positions = 2 * window + 8
        let ids = (0..<positions).map { seed[$0 % seed.count] }

        let (device, library, queue) = try environment()
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        // A full-attention visit keeps EVERY position, so its ring has to hold
        // the whole walk -- `maxRows` is `maxPositions` on those and the host
        // refuses a position past it by name.
        let forward = try Inkling2CPUForward(
            config: config, weights: source,
            options: Inkling2ForwardOptions(maxPositions: positions, kvStorage: .float32)
        )
        let weights = try Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let executor = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: weights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: 2_048
        )
        let arenaLine = try inkling2InstallExpertArenas(
            executor: executor, weights: weights, summary: summary, snapshot: snapshot,
            config: config, catalog: catalog, positions: 2_048
        )
        XCTAssertFalse(arenaLine.contains("no arena"), arenaLine)
        defer {
            executor.removeExpertArena()
            executor.repeatsVisitHalfRegion = 0
            executor.repeatsVisitHalfRegionMask = 0
            executor.recordsVisitTiming = false
            executor.quantizedProjections = nil
            forward.visitRunner = nil
            forward.positionRunner = nil
            forward.headRunner = nil
        }
        // The SHIPPED projection form. Slice 76's twelve-position control did
        // not install it, so its 24.62 ms is a BF16-projections walk and not
        // the graph the fixed point was taken on -- one more reason the two
        // numbers could not be subtracted.
        executor.quantizedProjections = try Inkling2QuantizedProjections.build(
            device: device, queue: queue, library: library,
            weights: weights, config: config
        )
        XCTAssertNotNil(executor.quantizedProjections, "the fused projections are the shipped form")

        XCTAssertTrue(
            (try? executor.canRunPositionSchedule()) == true,
            "the position loop is the shipped decode path and this probe needs it"
        )
        forward.visitRunner = { layer, pass, hidden, blockStates, messages, position in
            try executor.runVisit(
                layer: layer, pass: pass, hidden: hidden, blockStates: &blockStates,
                messages: messages, position: position, workspace: workspace
            )
        }
        forward.positionRunner = { position, embedding in
            try executor.runPosition(embedding, position: position, workspace: workspace)
        }
        forward.headRunner = { hidden in
            try executor.headLogits(hidden: hidden, workspace: workspace)
        }

        let plan = try config.makeVisitPlan()
        let fullVisits = plan.filter { $0.isFullAttention }.count
        let localVisits = plan.count - fullVisits
        XCTAssertGreaterThan(fullVisits, 0, "the fixture assumes both layer types run")
        XCTAssertGreaterThan(localVisits, 0)

        struct Run {
            let perPosition: [Double]
            let logits: [Float]
        }
        func walk(_ count: Int) throws -> Run {
            // Every arm starts from an EMPTY sequence: a walk appends a KV row a
            // visit a position, so a second run without this would attend over
            // the first run's rows instead of its own.
            forward.reset()
            var perPosition: [Double] = []
            perPosition.reserveCapacity(count)
            var logits: [Float] = []
            for (position, id) in ids.prefix(count).enumerated() {
                let began = DispatchTime.now().uptimeNanoseconds
                logits = try forward.forwardToken(token: UInt32(id), position: position)
                let ended = DispatchTime.now().uptimeNanoseconds
                perPosition.append(Double(ended - began) / 1e6)
            }
            return Run(perPosition: perPosition, logits: logits)
        }
        func median(_ values: [Double]) -> Double {
            let sorted = values.sorted()
            guard !sorted.isEmpty else { return 0 }
            return sorted.count % 2 == 1
                ? sorted[sorted.count / 2]
                : (sorted[sorted.count / 2 - 1] + sorted[sorted.count / 2]) / 2
        }
        func mean(_ values: ArraySlice<Double>) -> Double {
            guard !values.isEmpty else { return 0 }
            return values.reduce(0, +) / Double(values.count)
        }

        // A discarded walk first: the GPU ramps its clock over the first tens of
        // milliseconds of sub-millisecond dispatches (slice 52), and this arm is
        // the first thing the process does with a warm arena.
        let shallowCount = 12
        _ = try walk(positions)

        var shallow: [[Double]] = []
        var deep: [Run] = []
        for round in 0..<2 {
            let deepFirst = round % 2 == 0
            let first = try walk(deepFirst ? positions : shallowCount)
            let second = try walk(deepFirst ? shallowCount : positions)
            let deepRun = deepFirst ? first : second
            let shallowRun = deepFirst ? second : first
            deep.append(deepRun)
            shallow.append(shallowRun.perPosition)
        }

        // The repeats must be the SAME walk before any of their times is
        // quoted: this port's walks are bit-identical, and an arm that answered
        // something else priced a graph nobody ships.
        var moved = 0
        var worst: Float = 0
        var firstDivergence = -1
        let reference = deep[0].logits
        for index in 0..<min(reference.count, deep[1].logits.count) where
            reference[index] != deep[1].logits[index] {
            moved += 1
            if firstDivergence < 0 { firstDivergence = index }
            worst = max(worst, abs(reference[index] - deep[1].logits[index]))
        }
        XCTAssertEqual(
            moved, 0,
            "the two deep walks moved \(moved) of \(reference.count) logits "
                + "(worst \(worst) at \(firstDivergence))"
        )
        print("\u{1F50E} [inkling2 deep position] two walks of \(positions) positions are identical")

        // The sliding ring has to be FULL at the end, or "deep" is a claim.
        let localLayer = try XCTUnwrap(
            (0..<config.numHiddenLayers).first { config.isLocalLayer($0) }
        )
        let localState = forward.states[try forward.visitIndex(layer: localLayer, pass: 0)]
        XCTAssertTrue(localState.isFullAttention == false)
        XCTAssertEqual(
            localState.rowCount, window,
            "the walk has to leave every sliding ring at exactly its window"
        )
        let fullLayer = try XCTUnwrap(
            (0..<config.numHiddenLayers).first { !config.isLocalLayer($0) }
        )
        let fullState = forward.states[try forward.visitIndex(layer: fullLayer, pass: 0)]
        XCTAssertEqual(
            fullState.rowCount, positions,
            "a full-attention visit keeps every position, which is what makes it the "
                + "term a long context pays"
        )

        let shallowMilliseconds = median(shallow.flatMap { $0 })
        let deepSeries = zip(deep[0].perPosition, deep[1].perPosition).map { ($0 + $1) / 2 }
        let firstTwelve = Array(deepSeries.prefix(12))
        let firstWindowWalk = mean(deepSeries[0..<(window + 8)])
        let steady = median(Array(deepSeries.suffix(512)))
        print(String(
            format: "\u{1F50E} [inkling2 deep position] shallow (%d positions) %.2f ms a "
                + "position; the same stream's first %d positions %.2f ms, its first %d %.2f, "
                + "its last 512 %.2f",
            shallowCount, shallowMilliseconds, shallowCount, median(firstTwelve),
            window + 8, firstWindowWalk, steady
        ))

        // The series, bucketed: where the cost stops growing is the ring filling,
        // and a bucket table is the only way to see that it does stop.
        let buckets: [(String, Range<Int>)] = [
            ("0-11", 0..<12), ("12-63", 12..<64), ("64-255", 64..<256),
            ("256-511", 256..<512), ("512-1023", 512..<1_024),
            ("1024-1535", 1_024..<1_536), ("1536-\(positions - 1)", 1_536..<positions)
        ]
        for (label, range) in buckets {
            let clamped = range.lowerBound..<min(range.upperBound, deepSeries.count)
            guard clamped.lowerBound < clamped.upperBound else { continue }
            print(String(
                format: "\u{1F50E} [inkling2 deep position] positions %@: %.2f ms "
                    + "(mean of %d, first %.2f, last %.2f)",
                label, mean(deepSeries[clamped]), clamped.count,
                deepSeries[clamped.lowerBound], deepSeries[clamped.upperBound - 1]
            ))
        }

        // The reading the slice exists for. The port's fixed point came off a
        // 1,032-position walk, so it has to sit on the DEEP arm -- slice 76
        // concluded the opposite, on arithmetic, and this is the measurement
        // that decides it.
        let fixedPoint = 25.65
        print(String(
            format: "\u{1F50E} [inkling2 deep position] the fixed point %.2f sits %.2f from "
                + "this arm's first %d positions and %.2f from its steady state; the shallow "
                + "arm is %.2f away, i.e. the fixed point is a %@ figure",
            fixedPoint, abs(firstWindowWalk - fixedPoint), window + 8,
            abs(steady - fixedPoint), abs(shallowMilliseconds - fixedPoint),
            abs(firstWindowWalk - fixedPoint) < abs(shallowMilliseconds - fixedPoint)
                ? "DEEP-context" : "SHALLOW-context"
        ))
        XCTAssertLessThan(
            abs(firstWindowWalk - fixedPoint), abs(shallowMilliseconds - fixedPoint),
            "the port's fixed point was taken on a 1,032-position walk, so it has to be "
                + "closer to a deep arm than to a twelve-position one"
        )
        XCTAssertGreaterThan(
            steady, shallowMilliseconds,
            "a full ring cannot be cheaper than twelve rows"
        )
        let depthCost = steady - shallowMilliseconds
        print(String(
            format: "\u{1F50E} [inkling2 deep position] a real context costs %+.2f ms a "
                + "position (%.1f%% of %.2f) over the twelve-row form every probe in this "
                + "port has used",
            depthCost, depthCost / shallowMilliseconds * 100, shallowMilliseconds
        ))

        // What the kernel explains, at BOTH layer types and past the window.
        //
        // Slice 76's own lesson applies: a difference of two single-call WALL
        // clocks cannot price a sub-millisecond call -- the commit pickup jitters
        // by more than the piece -- so this is the buffer's own device window,
        // over several K values, with the call order rotated. The SWEEP is the
        // other half of it: two points (twelve rows and the window) say nothing
        // about the SHAPE of the growth, and a walk's own series does not climb
        // linearly, so interpolating between those two points would be the same
        // arithmetic slice 76 was corrected for.
        enum Rail: Int {
            /// The attention kernel's split and its combine.
            case attention = 16
        }
        func kernelCost(layer: Int, rows: Int) throws -> (visit: Double, kernel: Double) {
            let state = forward.states[try forward.visitIndex(layer: layer, pass: 0)]
            state.reset()
            state.attachRingFactory(executor.fp32RingFactory)
            let isFull = !config.isLocalLayer(layer)
            let kvWidth = isFull
                ? config.numKeyValueHeads * config.headDim
                : config.swaNumKeyValueHeads * config.swaHeadDim
            func row(_ seed: Int) -> [Float] {
                (0..<kvWidth).map { index in
                    Float((index &* 31 &+ seed &* 17) % 251) / 125 - 1
                }
            }
            let width = config.hiddenSize
            let queryInput = (0..<width).map { Float(($0 &* 13 &+ 61) % 97) / 97 - 0.5 }
            let keyInput = (0..<width).map { Float(($0 &* 7 &+ 62) % 89) / 89 - 0.5 }
            let valueInput = (0..<width).map { Float(($0 &* 11 &+ 63) % 83) / 83 - 0.5 }
            for index in 0..<rows {
                _ = try state.append(key: row(index), value: row(index + 5_000))
            }
            XCTAssertEqual(state.rowCount, rows, "the seeded ring has to hold what it was given")
            executor.recordsVisitTiming = true
            let profile = executor.visitProfile
            func pass(_ repeats: Int) throws -> (device: Double, dispatches: Int) {
                executor.repeatsVisitHalfRegion = repeats
                executor.repeatsVisitHalfRegionMask = Rail.attention.rawValue
                executor.resetDispatchCensus()
                executor.countsDispatches = true
                profile.reset()
                _ = try executor.attentionHalf(
                    layer: layer, state: state, queryInput: queryInput,
                    keyInput: keyInput, valueInput: valueInput,
                    position: state.committedPositions, workspace: workspace,
                    profile: profile
                )
                executor.countsDispatches = false
                return (
                    Double(profile.timing(.attentionTail).deviceNanoseconds) / 1e6,
                    executor.dispatchCensus
                )
            }
            for _ in 0..<3 { _ = try pass(0) }
            let control = try pass(0)
            XCTAssertEqual(
                try pass(1).dispatches - control.dispatches, 2,
                "one extra attention is its split and its combine"
            )
            XCTAssertGreaterThan(control.device, 0, "the window arm billed no device time")
            var byK: [[Double]] = [[], [], []]
            for round in 0..<5 {
                for step in (0..<3).map({ ($0 + round) % 3 }) {
                    byK[step].append(try pass(step).device)
                }
            }
            let points = (0..<3).map { (Double($0), median(byK[$0])) }
            let meanX = points.map(\.0).reduce(0, +) / 3
            let meanY = points.map(\.1).reduce(0, +) / 3
            let slope = points.map { ($0.0 - meanX) * ($0.1 - meanY) }.reduce(0, +)
                / points.map { ($0.0 - meanX) * ($0.0 - meanX) }.reduce(0, +)
            XCTAssertGreaterThan(
                slope, 0,
                "the kernel has to cost something at \(rows) rows for its price to be quoted"
            )
            return (control.device, slope)
        }

        var sliding: [(rows: Int, kernel: Double)] = []
        for rows in [12, 32, 64, 128, 256, 512, window] {
            sliding.append((rows, try kernelCost(layer: localLayer, rows: rows).kernel))
        }
        var full: [(rows: Int, kernel: Double)] = []
        for rows in [12, window, positions] {
            full.append((rows, try kernelCost(layer: fullLayer, rows: rows).kernel))
        }
        for (rows, kernel) in sliding {
            print(String(
                format: "\u{1F50E} [inkling2 deep position] a SLIDING visit at %d rows: one "
                    + "attention is %.4f ms (%.3f ms a position over %d visits)",
                rows, kernel, kernel * Double(localVisits), localVisits
            ))
        }
        for (rows, kernel) in full {
            print(String(
                format: "\u{1F50E} [inkling2 deep position] a FULL visit at %d rows: one "
                    + "attention is %.4f ms (%.3f ms a position over %d visits)",
                rows, kernel, kernel * Double(fullVisits), fullVisits
            ))
        }
        for index in 1..<sliding.count {
            XCTAssertGreaterThan(
                sliding[index].kernel, sliding[index - 1].kernel,
                "a sliding visit's kernel grows with the rows it attends over"
            )
        }
        for index in 1..<full.count {
            XCTAssertGreaterThan(
                full[index].kernel, full[index - 1].kernel,
                "a full visit's kernel grows with the rows it attends over, and past the "
                    + "window it keeps growing -- that is the term a long context pays"
            )
        }

        // The prediction, integrated over the walk rather than against one
        // point: each position attends over its own row count, so a bucket's
        // predicted growth is the mean of `48 x kernel(rows)` across it.
        func interpolate(_ table: [(rows: Int, kernel: Double)], _ rows: Int) -> Double {
            if rows <= table[0].rows { return table[0].kernel }
            for index in 1..<table.count where rows <= table[index].rows {
                let lower = table[index - 1]
                let upper = table[index]
                let span = Double(upper.rows - lower.rows)
                let fraction = Double(rows - lower.rows) / span
                return lower.kernel + (upper.kernel - lower.kernel) * fraction
            }
            return table[table.count - 1].kernel
        }
        func predictedAttention(_ position: Int) -> Double {
            let rows = position + 1
            return Double(localVisits) * interpolate(sliding, min(rows, window))
                + Double(fullVisits) * interpolate(full, rows)
        }
        let baseAttention = (0..<12).map(predictedAttention).reduce(0, +) / 12
        let baseMeasured = mean(deepSeries[0..<12])
        for (label, range) in buckets {
            let clamped = range.lowerBound..<min(range.upperBound, deepSeries.count)
            guard clamped.lowerBound < clamped.upperBound else { continue }
            let predicted = clamped.map { predictedAttention($0) }.reduce(0, +)
                / Double(clamped.count) - baseAttention
            print(String(
                format: "\u{1F50E} [inkling2 deep position] positions %@: measured %+.2f ms "
                    + "over the first twelve, the kernel predicts %+.2f of it",
                label, mean(deepSeries[clamped]) - baseMeasured, predicted
            ))
        }
        let steadyPredicted = predictedAttention(positions - 1) - baseAttention
        let steadyMeasured = steady - baseMeasured
        print(String(
            format: "\u{1F50E} [inkling2 deep position] at the end of the walk the kernel "
                + "predicts %+.2f ms of the %+.2f measured, i.e. %.0f%%, so %.2f ms of the "
                + "depth cost is NOT the attention read",
            steadyPredicted, steadyMeasured,
            steadyMeasured == 0 ? 0 : steadyPredicted / steadyMeasured * 100,
            steadyMeasured - steadyPredicted
        ))
        XCTAssertGreaterThan(
            steadyMeasured, 0.5 * steadyPredicted,
            "the measured depth cost is far below the kernel's own curve, so one of the two "
                + "instruments is not measuring what it says"
        )
        XCTAssertLessThan(
            steadyMeasured, 2 * steadyPredicted,
            "the measured depth cost is far above the kernel's own curve, so one of the two "
                + "instruments is not measuring what it says"
        )

        // The residue is ROW TRAFFIC, and the rate is what says so. A visit at
        // the window reads its whole ring: 1,024 rows x a KV width x two
        // regions. The isolated arm above writes those rows immediately before
        // it reads them, so they are cache-resident and the kernel pays for the
        // arithmetic alone; a walk's rows were written up to a window ago and
        // the bytes are real. Dividing the unexplained part by the volume is
        // the check that it is bytes and not a missing piece of the graph.
        let slidingRowBytes = window * config.swaNumKeyValueHeads * config.swaHeadDim
            * 2 * MemoryLayout<Float>.stride
        let fullRowBytes = positions * config.numKeyValueHeads * config.headDim
            * 2 * MemoryLayout<Float>.stride
        let rowBytes = Double(localVisits * slidingRowBytes + fullVisits * fullRowBytes)
        let residual = steadyMeasured - steadyPredicted
        print(String(
            format: "\u{1F50E} [inkling2 deep position] a position at the window reads "
                + "%.1f MB of KV rows, so the whole %+.2f ms is %.0f GB/s and the %+.2f the "
                + "kernel does not explain is %.0f GB/s",
            rowBytes / 1_048_576, steadyMeasured, rowBytes / (steadyMeasured / 1_000) / 1e9,
            residual, residual > 0 ? rowBytes / (residual / 1_000) / 1e9 : 0
        ))
        XCTAssertGreaterThan(
            rowBytes / (residual / 1_000) / 1e9, 50,
            "a residual rate below 50 GB/s would mean the unexplained part is not the row "
                + "bytes at all"
        )
        XCTAssertLessThan(
            rowBytes / (residual / 1_000) / 1e9, 800,
            "a residual rate above the machine's own bandwidth would mean the arithmetic is "
                + "wrong, so the volume or the time is"
        )

        // The terms a long context adds, per 1,024 rows, once the ring is full:
        // the sliding half saturates and only the full half does not.
        let perWindowOfFull = full[full.count - 1].kernel - full[full.count - 2].kernel
        print(String(
            format: "\u{1F50E} [inkling2 deep position] past the window a position pays "
                + "%+.3f ms for every further 1,024 rows (%d full visits x %+.4f), so the "
                + "sliding half of a position SATURATES and only the full half does not",
            perWindowOfFull * Double(fullVisits), fullVisits, perWindowOfFull
        ))
        withExtendedLifetime(engine) {}
    }

    func testWhatTheMixtureLegIsBoundByOnThePublishedSlotShape() throws {
        let marker = "/tmp/dynamoe_inkling2_mixture_leg"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("touch \(marker) to attribute the mixture's leg")
        }
        let (device, library, queue) = try environment()
        let hidden = 2_304, intermediate = 1_152, topK = 8
        let passes = 32, rounds = 6

        func pipeline(_ name: String) throws -> MTLComputePipelineState {
            let function = try XCTUnwrap(library.makeFunction(name: name), name)
            return try XCTUnwrap(try device.makeComputePipelineState(function: function), name)
        }
        func set32(_ encoder: MTLComputeCommandEncoder, _ value: UInt32, _ index: Int) {
            var copy = value
            encoder.setBytes(&copy, length: MemoryLayout<UInt32>.stride, index: index)
        }
        func set64(_ encoder: MTLComputeCommandEncoder, _ value: UInt64, _ index: Int) {
            var copy = value
            encoder.setBytes(&copy, length: MemoryLayout<UInt64>.stride, index: index)
        }
        func setFloat(_ encoder: MTLComputeCommandEncoder, _ value: Float, _ index: Int) {
            var copy = value
            encoder.setBytes(&copy, length: MemoryLayout<Float>.stride, index: index)
        }

        // MARK: The Inkling slot fixture

        let geometry = try XCTUnwrap(Inkling2ExpertSlotGeometry.make(
            gateUpRows: 2 * intermediate, gateUpRowStride: hidden / 2,
            gateUpScaleRowStride: hidden / 16,
            downRows: hidden, downRowStride: intermediate / 2,
            downScaleRowStride: intermediate / 16
        ))
        let address = geometry.slotAddress
        let slotBytes = geometry.slotBytes
        let slotBuffer = try XCTUnwrap(device.makeBuffer(
            length: topK * slotBytes, options: .storageModeShared
        ))
        let slotPointer = slotBuffer.contents()
            .bindMemory(to: UInt8.self, capacity: topK * slotBytes)
        for index in 0..<(topK * slotBytes) {
            let inSlot = index % slotBytes
            let isScale = (inSlot >= geometry.gateUpScaleOffset && inSlot < geometry.downWeightOffset)
                || inSlot >= geometry.downScaleOffset
            slotPointer[index] = isScale
                ? UInt8(56 + (index &* 7) % 5)
                : UInt8(1 + (index &* 37) % 0x7E)
        }

        var planEntries = (0..<topK).map {
            Inkling2RouteEntry(
                slot: UInt32($0), outerGateUp: 0.05, outerDown: 0.05, weight: 0.125
            )
        }
        let planBuffer = try XCTUnwrap(device.makeBuffer(
            bytes: &planEntries,
            length: topK * MemoryLayout<Inkling2RouteEntry>.stride,
            options: .storageModeShared
        ))
        let activation = try buffer(device, values(hidden, seed: 41))
        let routeGateUp = try buffer(
            device, [Float](repeating: 0, count: topK * 2 * intermediate)
        )
        let routeIntermediate = try buffer(
            device, [Float](repeating: 0, count: topK * intermediate)
        )
        let routeDown = try buffer(device, [Float](repeating: 0, count: topK * hidden))
        let accumulator = try buffer(device, [Float](repeating: 0, count: hidden))

        let swigluPipeline = try pipeline("inkling_softcapped_swiglu_interleaved_routes_f32")
        let accumulatePipeline = try pipeline("inkling_weighted_accumulate_plan_routes_f32")

        /// Production's four-dispatch visit: gate/up, the interleaved SwiGLU, the
        /// down projection, the weighted fold. The epilogue is the same for every
        /// arm, so an arm's number is the projection it changed.
        func encodeVisit(
            _ encoder: MTLComputeCommandEncoder,
            projection: MTLComputePipelineState,
            rows: Int,
            columns: Int,
            arena: Inkling2ScalarArena,
            swigluOnly: Bool = false,
            decodeTable: MTLBuffer? = nil
        ) {
            Inkling2SlotProjection.encodePlannedRoutes(
                pipeline: projection, encoder: encoder,
                slot: slotBuffer, plan: planBuffer, slotStride: slotBytes,
                address: address, isGateUp: true,
                input: activation, output: routeGateUp,
                inputRouteStride: 0, outputRouteStride: 2 * intermediate,
                routeCount: topK,
                rows: swigluOnly ? rows : 2 * intermediate,
                logicalColumns: swigluOnly ? columns : hidden,
                layout: .nvfp4, decodeTable: decodeTable, arena: arena
            )
            encoder.setComputePipelineState(swigluPipeline)
            encoder.setBuffer(routeGateUp, offset: 0, index: 0)
            encoder.setBuffer(routeIntermediate, offset: 0, index: 1)
            set32(encoder, UInt32(intermediate), 2)
            setFloat(encoder, 30, 3)
            setFloat(encoder, 30, 4)
            set32(encoder, UInt32(2 * intermediate), 5)
            set32(encoder, UInt32(intermediate), 6)
            encoder.dispatchThreads(
                MTLSize(width: intermediate, height: topK, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
            Inkling2SlotProjection.encodePlannedRoutes(
                pipeline: projection, encoder: encoder,
                slot: slotBuffer, plan: planBuffer, slotStride: slotBytes,
                address: address, isGateUp: false,
                input: routeIntermediate, output: routeDown,
                inputRouteStride: intermediate, outputRouteStride: hidden,
                routeCount: topK,
                rows: swigluOnly ? rows : hidden,
                logicalColumns: swigluOnly ? columns : intermediate,
                layout: .nvfp4, decodeTable: decodeTable, arena: arena
            )
            encoder.setComputePipelineState(accumulatePipeline)
            encoder.setBuffer(accumulator, offset: 0, index: 0)
            encoder.setBuffer(routeDown, offset: 0, index: 1)
            set32(encoder, UInt32(hidden), 3)
            encoder.setBuffer(planBuffer, offset: 0, index: 4)
            set32(encoder, UInt32(topK), 5)
            set32(encoder, UInt32(hidden), 6)
            encoder.dispatchThreads(
                MTLSize(width: hidden, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
        }

        /// A window of `passes` visits, GPU-timed, best of `rounds` with the first
        /// discarded. `calibration` shrinks the two projections to 32 rows by 32
        /// columns, so the same four launches carry almost no work and the window
        /// becomes the launch cost.
        func window(
            projection: MTLComputePipelineState, calibration: Bool,
            decodeTable: MTLBuffer? = nil
        ) throws -> Double {
            var best = Double.greatestFiniteMagnitude
            for round in 0..<rounds {
                let arena = Inkling2ScalarArena(device: device)
                let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                for _ in 0..<passes {
                    encodeVisit(
                        encoder, projection: projection,
                        rows: 32, columns: 32, arena: arena, swigluOnly: calibration,
                        decodeTable: decodeTable
                    )
                }
                encoder.endEncoding()
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                if let error = commandBuffer.error { throw error }
                arena.clear()
                guard commandBuffer.gpuEndTime > commandBuffer.gpuStartTime else { continue }
                let millis = (commandBuffer.gpuEndTime - commandBuffer.gpuStartTime)
                    * 1_000 / Double(passes)
                if round > 0 { best = min(best, millis) }
            }
            return best
        }

        // Slice 66 promoted the second arm: it is what the graph dispatches now,
        // and the first is the rounded control the answer gate walks beside it.
        let ladder: [(String, String)] = [
            ("rounded control", "inkling_expert_row_group1_plan_routes_f32"),
            ("production (no round)", "inkling_expert_row_noround_plan_routes_f32"),
            ("scale hoisted", "inkling_expert_row_hoist_routes_f32"),
            ("scale per 32", "inkling_expert_row_hoist_routes_p32_f32"),
        ]
        var arms: [(String, Double, Double)] = []
        var references: [String: [Float]] = [:]
        var floor = 0.0
        for (label, kernel) in ladder {
            let projection = try pipeline(kernel)
            let raw = try window(projection: projection, calibration: false)
            let launch = try window(projection: projection, calibration: true)
            floor = max(floor, launch)
            arms.append((label, raw, launch))
            references[label] = read(routeIntermediate, topK * intermediate)
        }

        // 8 experts x (2 x 1,152 x 2,304 gate/up + 2,304 x 1,152 down) values, which
        // is the same count in both tables: the twin reads the same logical expert.
        let valuesPerVisit = Double(topK) * Double(3 * intermediate * hidden)
        let slotRate = Double(topK * slotBytes)

        print("\u{1F4CA} [inkling2 mixture leg] \(slotRate / 1e6) MB of slots a visit, "
            + "\(passes) visits a window, \(rounds) rounds")
        let control = try XCTUnwrap(arms.first)
        for (label, raw, launch) in arms {
            let net = raw - launch
            var worst = 0.0
            if let reference = references[control.0], let output = references[label] {
                let scale = reference.map { abs($0) }.max() ?? 1
                for index in 0..<output.count {
                    worst = max(worst, Double(abs(output[index] - reference[index]) / max(scale, 1e-6)))
                }
            }
            print("\u{1F4CA} [inkling2 mixture leg] \(label): "
                + "raw \(String(format: "%.3f", raw)) ms, "
                + "launch \(String(format: "%.3f", launch)) ms, "
                + "net \(String(format: "%.3f", net)) ms a visit, "
                + "\(String(format: "%.0f", valuesPerVisit / (net / 1_000) / 1e9)) G values/s, "
                + "\(String(format: "%.0f", slotRate / (net / 1_000) / 1e9)) GB/s of slots, "
                + "worst |delta| \(String(format: "%.2f", 100 * worst))% of the control's max")
        }
        let controlNet = max(control.1 - control.2, 1e-6)
        let ladderNet = arms.dropFirst().map { ($0.0, ($0.1 - $0.2)) }
        if ladderNet.count == 3 {
            let round = controlNet - ladderNet[0].1
            let perValueScale = ladderNet[0].1 - ladderNet[1].1
            let scaleLoads = ladderNet[1].1 - ladderNet[2].1
            print("\u{1F4CA} [inkling2 mixture leg] of \(String(format: "%.3f", controlNet)) ms a visit: "
                + "round \(String(format: "%.3f", round)) ms "
                + "(\(String(format: "%.0f", 100 * round / controlNet))%), "
                + "per-value scale \(String(format: "%.3f", perValueScale)) "
                + "(\(String(format: "%.0f", 100 * perValueScale / controlNet))%), "
                + "scale LOADS \(String(format: "%.3f", scaleLoads)) "
                + "(\(String(format: "%.0f", 100 * scaleLoads / controlNet))%)")
            print("\u{1F4CA} [inkling2 mixture leg] the shipped visit x 48 is "
                + "\(String(format: "%.1f", 48 * controlNet)) ms a position "
                + "(the profile says 10.8, and slice 56 measured the per-route loop "
                + "31 launches a visit slower)")
        }

        // MARK: The DeepSeek twin

        let gateRows = intermediate, gateColumns = hidden
        let downRows = hidden, downColumns = intermediate
        let gateBlocks = gateColumns / 32, downBlocks = downColumns / 32
        let gateWeightCount = gateRows * gateColumns / 2
        let gateScaleCount = gateRows * gateBlocks
        let downWeightCount = downRows * downColumns / 2
        let downScaleCount = downRows * downBlocks

        func packed(_ count: Int, seed: Int) -> [UInt8] {
            (0..<count).map { UInt8(1 + (($0 &* 37 &+ seed &* 13) % 251)) }
        }
        func e8m0(_ count: Int, seed: Int) -> [UInt8] {
            (0..<count).map { UInt8(124 + (($0 &* 7 &+ seed) % 5)) }
        }
        func byteBuffer(_ values: [UInt8]) throws -> MTLBuffer {
            try XCTUnwrap(device.makeBuffer(
                bytes: values, length: values.count, options: .storageModeShared
            ))
        }
        let gateWeightBytes = packed(topK * gateWeightCount, seed: 3)
        let gateScaleBytes = e8m0(topK * gateScaleCount, seed: 5)
        let upWeightBytes = packed(topK * gateWeightCount, seed: 7)
        let upScaleBytes = e8m0(topK * gateScaleCount, seed: 11)
        let downWeightBytes = packed(topK * downWeightCount, seed: 13)
        let downScaleBytes = e8m0(topK * downScaleCount, seed: 17)
        let gateWeightBuffer = try byteBuffer(gateWeightBytes)
        let gateScaleBuffer = try byteBuffer(gateScaleBytes)
        let upWeightBuffer = try byteBuffer(upWeightBytes)
        let upScaleBuffer = try byteBuffer(upScaleBytes)
        let downWeightBuffer = try byteBuffer(downWeightBytes)
        let downScaleBuffer = try byteBuffer(downScaleBytes)

        let twinInput = try buffer(device, values(gateColumns, seed: 43))
        let twinIntermediate = try buffer(device, [Float](repeating: 0, count: gateRows))
        let twinAccumulator = try buffer(device, [Float](repeating: 0, count: downRows))
        let twinGateUp = try pipeline("dsv41_mxfp4_swiglu_gate_up_rows")
        let twinDown = try pipeline("dsv41_mxfp4_down_accumulate_rows")

        /// One expert of the twin, the DeepSeek port's own pair. Sixteen launches a
        /// visit against the Inkling arms' four, which the calibration arm prices.
        func encodeTwin(
            _ encoder: MTLComputeCommandEncoder, expert: Int, rows: Int, columns: Int
        ) {
            let gateUpRows = rows, gateUpColumns = columns
            encoder.setComputePipelineState(twinGateUp)
            encoder.setBuffer(
                gateWeightBuffer, offset: expert * gateWeightCount, index: 0
            )
            encoder.setBuffer(gateScaleBuffer, offset: expert * gateScaleCount, index: 1)
            encoder.setBuffer(upWeightBuffer, offset: expert * gateWeightCount, index: 2)
            encoder.setBuffer(upScaleBuffer, offset: expert * gateScaleCount, index: 3)
            encoder.setBuffer(twinInput, offset: 0, index: 4)
            encoder.setBuffer(twinIntermediate, offset: 0, index: 5)
            set64(encoder, 0, 6)
            set64(encoder, 0, 7)
            set64(encoder, 0, 8)
            set64(encoder, 0, 9)
            set32(encoder, UInt32(gateUpColumns), 10)
            set32(encoder, UInt32(gateUpRows), 11)
            setFloat(encoder, 30, 12)
            encoder.setThreadgroupMemoryLength(32 * 2 * MemoryLayout<Float>.stride, index: 0)
            encoder.dispatchThreadgroups(
                MTLSize(width: gateUpRows, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
            encoder.setComputePipelineState(twinDown)
            encoder.setBuffer(downWeightBuffer, offset: expert * downWeightCount, index: 0)
            encoder.setBuffer(downScaleBuffer, offset: expert * downScaleCount, index: 1)
            encoder.setBuffer(twinIntermediate, offset: 0, index: 2)
            encoder.setBuffer(twinAccumulator, offset: 0, index: 3)
            set64(encoder, 0, 4)
            set64(encoder, 0, 5)
            // Down is the gate/up pair transposed: `intermediate` inputs, `hidden`
            // outputs, so its inDim is the pair's outDim and not its inDim.
            set32(encoder, UInt32(gateUpRows), 6)
            set32(encoder, UInt32(gateUpColumns), 7)
            setFloat(encoder, 0.125, 8)
            encoder.setThreadgroupMemoryLength(32 * MemoryLayout<Float>.stride, index: 0)
            encoder.dispatchThreadgroups(
                MTLSize(width: gateUpColumns, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
        }

        // One expert, one dispatch, read back: the twin is a number only if it
        // computed the mixture. The host rule sums each 32-value block's dot and
        // meets that block's E8M0 scale, which is the kernel's own order.
        do {
            let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
            let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
            encodeTwin(encoder, expert: 0, rows: intermediate, columns: hidden)
            encoder.endEncoding()
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            if let error = commandBuffer.error { throw error }
        }
        let twinActivation = read(twinIntermediate, intermediate)
        let twinOutput = read(twinAccumulator, downRows)
        func unpackE2M1(_ nibble: UInt8) -> Float {
            let table: [Float] = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
            let magnitude = table[Int(nibble & 0x07)]
            return (nibble & 0x08) != 0 ? -magnitude : magnitude
        }
        func decodeE8M0(_ byte: UInt8) -> Float {
            byte == 0 ? 0 : powf(2, Float(byte) - 127)
        }
        var worstTwin = 0.0
        for row in 0..<8 {
            var total: Float = 0
            for block in 0..<downBlocks {
                var dot: Float = 0
                for offset in 0..<32 {
                    let column = block * 32 + offset
                    let byte = downWeightBytes[row * (downColumns / 2) + column / 2]
                    let nibble = (column & 1) == 0 ? (byte & 0xF) : (byte >> 4)
                    dot += unpackE2M1(nibble) * twinActivation[column]
                }
                total += dot * decodeE8M0(downScaleBytes[row * downBlocks + block])
            }
            let expected = 0.125 * total
            let scale = max(abs(expected), 1e-6)
            worstTwin = max(worstTwin, Double(abs(twinOutput[row] - expected) / scale))
        }
        XCTAssertLessThan(worstTwin, 1e-4, "the twin's down projection is not the rule")
        print("\u{1F4CA} [inkling2 mixture leg] the twin's down rows match the host rule to "
            + "\(String(format: "%.1e", worstTwin))")

        func twinWindow(calibration: Bool) throws -> Double {
            var best = Double.greatestFiniteMagnitude
            for round in 0..<rounds {
                let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())
                let encoder = try XCTUnwrap(commandBuffer.makeComputeCommandEncoder())
                for _ in 0..<passes {
                    for expert in 0..<topK {
                        encodeTwin(
                            encoder, expert: expert,
                            rows: calibration ? 32 : intermediate,
                            columns: calibration ? 32 : hidden
                        )
                    }
                }
                encoder.endEncoding()
                commandBuffer.commit()
                commandBuffer.waitUntilCompleted()
                if let error = commandBuffer.error { throw error }
                guard commandBuffer.gpuEndTime > commandBuffer.gpuStartTime else { continue }
                let millis = (commandBuffer.gpuEndTime - commandBuffer.gpuStartTime)
                    * 1_000 / Double(passes)
                if round > 0 { best = min(best, millis) }
            }
            return best
        }

        let twinRaw = try twinWindow(calibration: false)
        let twinLaunch = try twinWindow(calibration: true)
        let twinNet = twinRaw - twinLaunch
        let twinBytes = Double(topK) * Double(
            2 * (gateWeightCount + gateScaleCount) + downWeightCount + downScaleCount
        )
        print("\u{1F4CA} [inkling2 mixture leg] deepseek twin: "
            + "raw \(String(format: "%.3f", twinRaw)) ms, "
            + "launch \(String(format: "%.3f", twinLaunch)) ms, "
            + "net \(String(format: "%.3f", twinNet)) ms a visit, "
            + "\(String(format: "%.0f", valuesPerVisit / (twinNet / 1_000) / 1e9)) G values/s, "
            + "\(String(format: "%.0f", twinBytes / (twinNet / 1_000) / 1e9)) GB/s of its bytes, "
            + "\(String(format: "%.2f", controlNet / max(twinNet, 1e-6)))x the shipped leg")
        // The old line here subtracted the twin's visit x 48 from 10.8, the
        // MMAP profile's mixture stage, and called the difference the port's
        // per-value arithmetic. That was a comparison of two different
        // quantities: slice 73 measures the shipped form in THIS window, so the
        // residual is printed below and no bound is inferred from 10.8.
        print("\u{1F4CA} [inkling2 mixture leg] the twin's visit x 48 is "
            + "\(String(format: "%.1f", 48 * twinNet)) ms a position at this window's "
            + "rate; the shipped form's own figure is below")

        // SLICE 73: the residual against the twin on TODAY'S shipped form, in the
        // SAME window. The plan has carried "1.24x" since slice 65, and that
        // number was taken before slice 66 removed the per-value round (35% of
        // this leg) and before slice 72 moved the decode into threadgroup memory,
        // so it describes a kernel that no longer exists. `shipped` sandwiches
        // the twin so a first-pass clock effect cannot decide the comparison.
        let shippedTable = try XCTUnwrap(device.makeBuffer(
            bytes: Inkling2ExpertRowDispatch.decodeTableValues(),
            length: Inkling2ExpertRowDispatch.decodeTableValues().count
                * MemoryLayout<Float>.stride,
            options: .storageModeShared
        ))
        let shippedPipeline = try pipeline(Inkling2ExpertRowDispatch.plannedRoutesKernelName)
        var shippedNets: [Double] = []
        for _ in 0..<2 {
            let raw = try window(
                projection: shippedPipeline, calibration: false, decodeTable: shippedTable
            )
            let launch = try window(
                projection: shippedPipeline, calibration: true, decodeTable: shippedTable
            )
            shippedNets.append(raw - launch)
        }
        let shippedNet = shippedNets.min() ?? 0
        print("\u{1F4CA} [inkling2 mixture leg] slice 73's residual: shipped "
            + "\(String(format: "%.3f", shippedNets[0]))/\(String(format: "%.3f", shippedNets[1])) ms, "
            + "twin \(String(format: "%.3f", twinNet)) ms -- shipped is "
            + "\(String(format: "%.3f", shippedNet / max(twinNet, 1e-6)))x the twin, "
            + "\(String(format: "%.1f", 48 * shippedNet)) ms a position "
            + "(the plan's stale 1.24x came from 0.107 against 0.086 before slices 66 and 72)")
        XCTAssertGreaterThan(
            shippedNet, 0,
            "the shipped arm has to be above its own launch floor, or the ratio means nothing"
        )

        // The ladder must not have moved a value by more than its own arithmetic
        // explains: a wrong row or a wrong route would show as O(1) here.
        for (label, raw, launch) in arms {
            XCTAssertGreaterThan(raw, launch, "\(label) is under its own launch floor")
            XCTAssertTrue(references[label]?.contains { $0.isFinite } == true, label)
        }
    }

    /// The arithmetic itself, at a value the two rules DISAGREE about.
    ///
    /// `testTheExpertRowMatchesTheHostRule` proves each kernel computes its host
    /// rule; this proves WHICH rule the production kernel implements, because a
    /// round reinstated in the kernel (or left in the host) is otherwise a
    /// number nothing looks at. One E2M1 code is scaled by `1025/1024`, so the
    /// dequantized value is `1.0009765625` and its BF16 neighbour is exactly
    /// `1.0`: the difference is a different number, not a rounding-sized one.
    func testTheShippedExpertRowHoldsTheDequantizedValueAtFp32() throws {
        let (device, _, _) = try environment()
        let columns = 16, blockSize = 16
        let packed = [Inkling2Element.packE2M1Pair(low: 1.0, high: 0.0)]
            + [UInt8](repeating: 0, count: columns / 2 - 1)
        let scales = [Inkling2Element.encodeE4M3(1.0)]
        let amax: Float = 1025, denominator: Float = 1024
        let outerScale = amax / denominator
        let matrix = Inkling2PackedExpertMatrix(
            layout: .nvfp4, weight: packed, weightRowStride: columns / 2,
            scales: scales, scaleRowStride: 1,
            rows: 1, logicalColumns: columns,
            expertAmax: amax, outerScaleDenominator: denominator
        )
        var input = [Float](repeating: 0, count: columns)
        input[0] = 1
        XCTAssertEqual(matrix.value(row: 0, column: 0), 1.0009765625)
        let fp32Rule = matrix.project(row: 0, input: input)
        let roundedRule = matrix.projectRoundedToBF16(row: 0, input: input)
        XCTAssertEqual(fp32Rule, 1.0009765625)
        XCTAssertEqual(roundedRule, 1.0)
        XCTAssertGreaterThan(
            abs(fp32Rule - roundedRule), 1e-4, "the two rules must disagree")

        func project(_ name: String) throws -> Float {
            let weightBuffer = try XCTUnwrap(device.makeBuffer(
                bytes: packed, length: packed.count, options: .storageModeShared))
            let scaleBuffer = try XCTUnwrap(device.makeBuffer(
                bytes: scales, length: scales.count, options: .storageModeShared))
            let inputBuffer = try buffer(device, input)
            let output = try buffer(device, [Float(0)])
            let scalars = [UInt32(columns), UInt32(columns / 2), UInt32(1), UInt32(blockSize)]
            let scalarBuffers = try scalars.map { try buffer(device, [$0]) }
            let layoutBuffer = try XCTUnwrap(device.makeBuffer(
                bytes: [true], length: 1, options: .storageModeShared))
            let outer = try buffer(device, [outerScale])
            let weightOffset = try buffer(device, [UInt64(0)])
            let scaleOffset = try buffer(device, [UInt64(0)])
            let rows = try buffer(device, [UInt32(1)])
            try run(
                name, threads: (1, 1, 1),
                threadgroup: (Inkling2ExpertRowDispatch.threadgroup, 1, 1),
                threadgroupMemory: 32 * MemoryLayout<Float>.stride,
                byThreadgroup: true
            ) { encoder in
                encoder.setBuffer(weightBuffer, offset: 0, index: 0)
                encoder.setBuffer(scaleBuffer, offset: 0, index: 1)
                encoder.setBuffer(inputBuffer, offset: 0, index: 2)
                encoder.setBuffer(output, offset: 0, index: 3)
                for (index, b) in scalarBuffers.enumerated() {
                    encoder.setBuffer(b, offset: 0, index: 4 + index)
                }
                encoder.setBuffer(layoutBuffer, offset: 0, index: 8)
                encoder.setBuffer(outer, offset: 0, index: 9)
                encoder.setBuffer(weightOffset, offset: 0, index: 10)
                encoder.setBuffer(scaleOffset, offset: 0, index: 11)
                encoder.setBuffer(rows, offset: 0, index: 12)
            }
            return read(output, 1)[0]
        }

        let production = try project(Inkling2ExpertRowDispatch.kernelName)
        XCTAssertEqual(production, fp32Rule, accuracy: 1e-7)
        let control = try project(Inkling2ExpertRowDispatch.roundedKernelName)
        XCTAssertEqual(control, roundedRule, accuracy: 1e-7)
    }

    /// Slice 66's answer gate: the pre-slice-66 arithmetic and the shipped one,
    /// walked over the same 1,032 positions of one token stream.
    ///
    /// Dropping the per-value BF16 round is a NUMERICS change. It moves the port
    /// toward the reference -- Transformers dequantizes the packed pair at FP32,
    /// and this port's host graph reproduces the reference's own FP32 opening --
    /// but "toward" is an argument until the answer is walked. Both arms run the
    /// shipped schedule and the shipped kernels; `Inkling2ExpertRowDispatch
    /// .variant` switches the mixture's three kernels and NOTHING else, so every
    /// other stage is bit-identical between the arms and the only thing under
    /// test is the rule.
    ///
    /// The bar is the continuation and the margin, never a per-logit tolerance.
    /// The change perturbs every dequantized weight by up to half a BF16 ulp,
    /// which 24 layers of residual arithmetic amplify into a width a fixed bar
    /// cannot name. MEASURED: four of the walk's 1,032 positions pick a
    /// different greedy token, identically in both rounds -- so the arms are
    /// deterministically different and a "no token may move" bar is false, not
    /// strict. What the case asserts instead is the property that makes four
    /// moves acceptable: every moved position was decided by the walk's own
    /// near-tie margin (its smaller top-1/top-2 gap lies in the bottom 5% of the
    /// arm's gaps), which is what a perturbation of this size can flip. A
    /// structural mistake -- a dropped scale, a wrong stride, a reinstated round
    /// on one side only -- moves tokens wherever it likes, so it fails that
    /// assertion rather than passing it. The reference's own eight-token opening
    /// still matches (`testATurnAnswersAfterAToolResultOnThePublishedCheckpoint`),
    /// and it is the reference, not this test, that decides which arithmetic is
    /// right: the reference's own BF16 run flips at index 4 of that opening where
    /// its FP32 run does not.
    ///
    /// Opt-in: `touch /tmp/dynamoe_inkling2_round_position` (~4 min at `-O`).
    func testTheRoundFreeMixtureKeepsTheContinuation() throws {
        let marker = "/tmp/dynamoe_inkling2_round_position"
        guard FileManager.default.fileExists(atPath: marker) else {
            throw XCTSkip("opt-in: touch \(marker) (the round-free answer gate)")
        }
        let snapshot = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(Inkling2PublishedTensorTests.snapshotRelativePath)
        guard FileManager.default.fileExists(atPath: snapshot.path) else {
            throw XCTSkip("Inkling 2 snapshot is not downloaded at \(snapshot.path)")
        }
        let (device, library, queue) = try environment()
        let engine = try DynaMoeEngine(filePath: snapshot.path)
        let rawSummary = try engine.getSummary()
        let summary = try inkling2MetalReadySummary(rawSummary)
        let config = try Inkling2Config.decode(
            contentsOf: snapshot.appendingPathComponent("config.json")
        )
        let catalog = Inkling2WeightCatalog(
            mainFile: summary.tensors.map { Inkling2TensorRef(metadata: $0) },
            layerCount: config.numHiddenLayers
        )
        let shardBuffers = try inkling2MetalShardBuffers(summary, device: device)
        let source = Inkling2SnapshotWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers
        )
        let deviceWeights = Inkling2DeviceWeights(
            config: config, catalog: catalog, shardBuffers: shardBuffers,
            fileOrigins: InferenceEngine.shardFileOrigins(original: rawSummary, segmented: summary)
        )
        let tokenizer = try DynaMoeTokenizer(
            tokenizerPath: snapshot.appendingPathComponent("tokenizer.json").path
        )
        let seed = try tokenizer.encode(
            text: "The quick brown fox jumps over the lazy dog, and the dog does not mind it at all."
        ).map { Int($0) }
        let window = config.slidingWindowSize
        XCTAssertEqual(window, 1_024)
        let positions = window + 8
        let ids = (0..<positions).map { seed[$0 % seed.count] }

        let forward = try Inkling2CPUForward(
            config: config, weights: source,
            options: Inkling2ForwardOptions(maxPositions: positions, kvStorage: .float32)
        )
        let executor = try Inkling2MetalForward(
            device: device, library: library, queue: queue,
            weights: deviceWeights, host: forward
        )
        let workspace = try Inkling2DeviceWorkspace(
            device: device, config: config, stagedPositions: positions, storage: .float32
        )
        defer {
            forward.visitRunner = nil
            forward.positionRunner = nil
            forward.headRunner = nil
            executor.removeExpertArena()
            Inkling2ExpertRowDispatch.variant = .production
        }
        _ = try inkling2InstallExpertArenas(
            executor: executor, weights: deviceWeights, summary: summary,
            snapshot: snapshot, config: config, catalog: catalog,
            positions: positions, kvElementBytes: Inkling2KVStorage.float32.bytesPerElement
        )
        executor.quantizedProjections = try Inkling2QuantizedProjections.build(
            device: device, queue: queue, library: library,
            weights: deviceWeights, config: config
        )
        forward.headRunner = { hidden in
            try executor.headLogits(hidden: hidden, workspace: workspace)
        }

        struct Row {
            let token: Int
            let maximum: Float
            let runnerUp: Float
        }
        func summarize(_ row: [Float]) -> Row {
            var token = 0
            var maximum = -Float.infinity
            var runnerUp = -Float.infinity
            for (index, value) in row.enumerated() {
                if value > maximum {
                    runnerUp = maximum
                    maximum = value
                    token = index
                } else if value > runnerUp {
                    runnerUp = value
                }
            }
            return Row(token: token, maximum: maximum, runnerUp: runnerUp)
        }

        /// One whole walk, timed. The two arms differ in one dispatch's kernel, so
        /// the wall times are directly comparable and the saving is measured on
        /// the SAME positions the answer gate is.
        func walk(
            _ variant: Inkling2ExpertRowDispatch.Variant
        ) throws -> (rows: [Row], milliseconds: Double) {
            Inkling2ExpertRowDispatch.variant = variant
            forward.reset()
            forward.visitRunner = nil
            forward.positionRunner = { position, embedding in
                try executor.runPosition(embedding, position: position, workspace: workspace)
            }
            var rows: [Row] = []
            rows.reserveCapacity(positions)
            let began = DispatchTime.now().uptimeNanoseconds
            for (position, id) in ids.enumerated() {
                rows.append(
                    summarize(try forward.forwardToken(token: UInt32(id), position: position)))
            }
            let milliseconds = Double(DispatchTime.now().uptimeNanoseconds - began)
                / 1e6 / Double(positions)
            return (rows, milliseconds)
        }

        _ = try walk(.production)
        _ = try walk(.rounded)

        for round in 0..<2 {
            let productionFirst = round % 2 == 0
            let first = try walk(productionFirst ? .production : .rounded)
            let second = try walk(productionFirst ? .rounded : .production)
            let production = (productionFirst ? first : second).rows
            let rounded = (productionFirst ? second : first).rows
            let productionMilliseconds = (productionFirst ? first : second).milliseconds
            let roundedMilliseconds = (productionFirst ? second : first).milliseconds
            // Two formats rather than one: `String(format:)` takes a Swift String
            // through `%@`, and `%s` on one is a crash rather than a diagnostic.
            let times = String(
                format: "%.2f ms/position against %.2f rounded",
                productionMilliseconds, roundedMilliseconds)
            let saving = String(
                format: "-%.2f ms (-%.1f%%)",
                roundedMilliseconds - productionMilliseconds,
                (roundedMilliseconds - productionMilliseconds) / roundedMilliseconds * 100)
            print("🔎 [inkling2 round position] round \(round): " + times + ", " + saving)
            XCTAssertEqual(production.count, rounded.count)
            var moved: [(position: Int, from: Int, to: Int, gap: Double)] = []
            var notFinite = 0
            var negativeGap = 0
            var worstMaximum = 0.0
            var totalMaximum = 0.0
            var smallestGap = Double.infinity
            var gaps: [Double] = []
            gaps.reserveCapacity(positions)
            for (position, pair) in zip(production, rounded).enumerated() {
                let gap = Double(pair.0.maximum - pair.0.runnerUp)
                let roundedGap = Double(pair.1.maximum - pair.1.runnerUp)
                if pair.0.token != pair.1.token {
                    moved.append((
                        position: position, from: pair.0.token, to: pair.1.token,
                        gap: Swift.min(gap, roundedGap)
                    ))
                }
                if !pair.0.maximum.isFinite || !pair.1.maximum.isFinite {
                    notFinite += 1
                    continue
                }
                let drift = abs(Double(pair.0.maximum) - Double(pair.1.maximum))
                worstMaximum = Swift.max(worstMaximum, drift)
                totalMaximum += drift
                gaps.append(Swift.min(gap, roundedGap))
                smallestGap = Swift.min(smallestGap, Swift.min(gap, roundedGap))
                if gap <= 0 || roundedGap <= 0 { negativeGap += 1 }
            }
            // The walk's own near-tie tail: the bottom 5% of the margins it
            // decided on. A flip is explained by this perturbation only if the
            // position was one of those.
            let sorted = gaps.sorted()
            let tailIndex = Swift.max(0, Swift.min(sorted.count - 1, sorted.count / 20))
            let tail = sorted.isEmpty ? 0 : sorted[tailIndex]
            let drift = String(format: "%.2e", worstMaximum)
            let mean = String(format: "%.2e", totalMaximum / Double(Swift.max(1, gaps.count)))
            let gap = String(format: "%.2e", smallestGap)
            let tailText = String(format: "%.2e", tail)
            print(
                "🔎 [inkling2 round position] round \(round): tokens moved \(moved.count) of "
                    + "\(positions), worst top-1 drift " + drift + ", mean drift " + mean
                    + ", smallest gap " + gap + ", near-tie tail " + tailText
                    + ", non-finite \(notFinite)"
            )
            for move in moved {
                let text = String(format: "margin %.2e", move.gap)
                print(
                    "🔎 [inkling2 round position]   position \(move.position): "
                        + "\(move.from) -> \(move.to), " + text
                )
            }
            XCTAssertGreaterThan(
                worstMaximum, 0,
                "the two arms must be different arithmetic: no position's top-1 moved at all"
            )
            XCTAssertEqual(notFinite, 0, "every position's maximum must be finite on both arms")
            XCTAssertEqual(negativeGap, 0, "a position's top-1 must stay ahead of its runner-up")
            for move in moved {
                XCTAssertLessThanOrEqual(
                    move.gap, tail,
                    "position \(move.position) flipped a token it had decided by more than the "
                        + "walk's near-tie margin"
                )
            }
        }
    }
}
