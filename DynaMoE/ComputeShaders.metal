//
//  ComputeShaders.metal
//  DynaMoE
//
//  Created by Derek Parris on 8/18/26.
//

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// No FMA contraction, file-wide.
//
// The block GEMV (`nemo_bf16_gemv_rows8`) and the per-position GEMV
// (`bf16_gemv_rows`) are the same arithmetic in the same lane order, but the
// compiler contracts the eight-position loop's multiply-adds and not the
// one-position loop's, so a block's slots 1..7 differed from the per-position
// path by 1 ULP. That difference is enough to move a resumed turn 0.57 from a
// fresh run through 40 blocks of BF16-rounded wide-residual writes and top-10
// routing (`NemoChonkDeviceResumeTests`), which is over the calibrated 0.5 bar.
//
// Turning contraction off for the whole file makes the two kernels
// bit-identical on every shape the model uses (verified on 3072x3072,
// 3072x12288, 262144x3072 and the rest), so the block path is a scheduling
// change and not a numeric one. It also changes `bf16_gemv_rows`'s own output
// by 1 ULP on some rows; the calibrated parity gate re-measures that, and the
// host reference is BLAS `sgemv`, whose summation order is neither form's.
#pragma clang fp contract(off)

/// Unpacks an FP8 (E4M3) byte into an unscaled FP32 float
inline float unpack_e4m3(uchar u) {
    uint sign = (u >> 7) & 0x01;
    uint exp  = (u >> 3) & 0x0F;
    uint mant = u & 0x07;
    
    float val = 0.0f;
    if (exp == 0) {
        val = ((float)mant / 8.0f) * 0.015625f; // Subnormal (2^-6)
    } else {
        val = (1.0f + ((float)mant / 8.0f)) * pow(2.0f, (float)exp - 7.0f); // Normalized
    }
    return sign ? -val : val;
}

/// Decodes an OCP MXFP8 E8M0 scale byte into a floating-point multiplier
inline float decode_e8m0_scale(uchar s) {
    if (s == 0) return 0.0f;
    return exp2((float)s - 127.0f); // 2^(s - 127)
}

/// Converts a BF16 (bfloat16) word into an IEEE FP32 float
inline float bf16_to_fp32(ushort u) {
    uint32_t bits = ((uint32_t)u) << 16;
    return as_type<float>(bits);
}

/// Reads four consecutive bf16 values as a `ushort4` without assuming 8-byte
/// alignment. Safetensors/FlashMoE tensor offsets are only guaranteed 2-byte
/// aligned, so a direct `ushort4*` load from a weight base can be misaligned
/// and read garbage on Apple GPUs. Scalar 2-byte loads are always safe.
inline ushort4 load_ushort4_unaligned(device const ushort* p) {
    return ushort4(p[0], p[1], p[2], p[3]);
}

inline ushort read_u16_unaligned(device const uchar* p) {
    return (ushort)p[0] | ((ushort)p[1] << 8);
}

inline float read_bf16_unaligned(device const uchar* p) {
    ushort val = (ushort)p[0] | ((ushort)p[1] << 8);
    uint32_t bits = ((uint32_t)val) << 16;
    return as_type<float>(bits);
}

inline float read_f16_unaligned(device const uchar* p) {
    ushort val = (ushort)p[0] | ((ushort)p[1] << 8);
    return (float)as_type<half>(val);
}

inline uint32_t read_u32_unaligned(device const uchar* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

inline float read_f32_unaligned(device const uchar* p) {
    uint32_t bits = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    return as_type<float>(bits);
}

/// MSL Kernel: Unpacks 4 FP8 weights per U32 word and scales them via paired U8 block scales
kernel void dequantize_mxfp8_paired(
    device const uchar* rawBaseBuffer [[buffer(0)]],
    device float* outputPreview [[buffer(1)]],
    constant uint64_t& weightOffset [[buffer(2)]],
    constant uint64_t& scaleOffset [[buffer(3)]],
    uint id [[thread_position_in_grid]]
) {
    // 1. Extract raw FP8 byte (4 packed weights per U32 word)
    uint32_t u32_index = id / 4;
    uint32_t byte_in_u32 = id % 4;
    
    device const uint32_t* u32Weights = (device const uint32_t*)(rawBaseBuffer + weightOffset);
    uint32_t packedWord = u32Weights[u32_index];
    uchar rawFp8Byte = (packedWord >> (byte_in_u32 * 8)) & 0xFF;
    
    // 2. Fetch block scale (1 U8 scale per 8 weights)
    uint32_t scale_index = id / 8;
    device const uchar* scales = rawBaseBuffer + scaleOffset;
    uchar scaleByte = scales[scale_index];
    
    // 3. Dequantize FP8 weight and apply block scaling
    float unscaledWeight = unpack_e4m3(rawFp8Byte);
    float blockScale = decode_e8m0_scale(scaleByte);
    
    outputPreview[id] = unscaledWeight * blockScale;
}

/// MSL Kernel: Looks up token IDs in mapped MXFP8 embedding tables and outputs hidden state h_0
kernel void lookup_embeddings_mxfp8(
    device const uchar* rawBaseBuffer [[buffer(0)]],
    device const uint32_t* tokenIds [[buffer(1)]],
    device float* outputHiddenStates [[buffer(2)]],
    device const uchar* rawScaleBuffer [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& hiddenDim [[buffer(6)]], // e.g., 2048, 3072
    uint id [[thread_position_in_grid]]
) {
    uint tokenIdx = id / hiddenDim;
    uint dimIdx = id % hiddenDim;
    uint32_t targetTokenId = tokenIds[tokenIdx];
    
    // 1. Calculate row offsets for target token ID
    uint64_t byteOffset = weightOffset + ((uint64_t)targetTokenId * hiddenDim) + dimIdx;
    uchar rawFp8Byte = rawBaseBuffer[byteOffset];
    
    // 2. Fetch block scale (32 weights share 1 scale byte)
    uint32_t scalesPerRow = hiddenDim / 32;
    uint64_t scaleGlobalIdx = scaleOffset + ((uint64_t)targetTokenId * scalesPerRow) + (dimIdx / 32);
    uchar scaleByte = rawScaleBuffer[scaleGlobalIdx];
    
    // 3. Dequantize and write to output hidden state h_0
    float unscaledWeight = unpack_e4m3(rawFp8Byte);
    float blockScale = decode_e8m0_scale(scaleByte);
    
    outputHiddenStates[id] = unscaledWeight * blockScale;
}

/// MSL Kernel: Unpacks BF16 (bfloat16) embedding rows into FP32 h_0 hidden state
kernel void lookup_embeddings_bf16(
    device const ushort* rawBaseBuffer [[buffer(0)]],
    device const uint32_t* tokenIds [[buffer(1)]],
    device float* outputHiddenStates [[buffer(2)]],
    constant uint64_t& weightOffset [[buffer(3)]],
    constant uint32_t& hiddenDim [[buffer(4)]],
    uint id [[thread_position_in_grid]]
) {
    uint tokenIdx = id / hiddenDim;
    uint dimIdx = id % hiddenDim;
    uint32_t targetTokenId = tokenIds[tokenIdx];
    
    // Calculate 16-bit word offset for target token row
    uint64_t baseUshortOffset = weightOffset / 2;
    uint64_t globalIdx = baseUshortOffset + ((uint64_t)targetTokenId * hiddenDim) + dimIdx;
    
    // Convert BF16 to FP32 by bit-shifting top 16 bits
    ushort rawBf16 = rawBaseBuffer[globalIdx];
    outputHiddenStates[id] = bf16_to_fp32(rawBf16);
}

/// MSL Kernel: MoE Top-K Router
/// Computes expert gating logits (z = W_gate * h), extracts top-K expert IDs, and applies normalized Softmax.
kernel void moe_router_topk_bf16(
    device const ushort* rawBaseBuffer [[buffer(0)]],
    device const float* inputHiddenState [[buffer(1)]],
    device uint32_t* outExpertIndices [[buffer(2)]],
    device float* outRoutingWeights [[buffer(3)]],
    constant uint64_t& gateWeightOffset [[buffer(4)]],
    constant uint32_t& hiddenDim [[buffer(5)]],
    constant uint32_t& numExperts [[buffer(6)]],
    constant uint32_t& topK [[buffer(7)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tokenIdx [[threadgroup_position_in_grid]]
) {
    // Shared threadgroup memory for expert logits (supports up to 256 experts)
    threadgroup float sharedLogits[256];
    
    // 1. Each thread computes the dot-product logit for expert `tid`
    if (tid < numExperts && tid < 256) {
        uint64_t baseUshortOffset = gateWeightOffset / 2;
        uint64_t rowOffset = baseUshortOffset + ((uint64_t)tid * (uint64_t)hiddenDim);
        device const float* tokenH = inputHiddenState + (tokenIdx * hiddenDim);
        device const ushort* wRow = rawBaseBuffer + rowOffset;
        
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        uint32_t num4 = hiddenDim / 4;
        for (uint32_t i = 0; i < num4; i++) {
            uint32_t d = i * 4;
            sum0 += bf16_to_fp32(wRow[d + 0]) * tokenH[d + 0];
            sum0 += bf16_to_fp32(wRow[d + 1]) * tokenH[d + 1];
            sum1 += bf16_to_fp32(wRow[d + 2]) * tokenH[d + 2];
            sum1 += bf16_to_fp32(wRow[d + 3]) * tokenH[d + 3];
        }
        sharedLogits[tid] = sum0 + sum1;
    }
    
    threadgroup_barrier(mem_flags::mem_threadgroup);
    
    // 2. Thread 0 extracts Top-K experts and computes numerically stable Softmax
    if (tid == 0) {
        uint32_t topIndices[32];
        float topValues[32];
        uint32_t k = min(topK, (uint32_t)32);
        
        for (uint32_t i = 0; i < k; i++) {
            topValues[i] = -INFINITY;
            topIndices[i] = 0;
        }
        
        uint32_t validExperts = min(numExperts, (uint32_t)256);
        for (uint32_t e = 0; e < validExperts; e++) {
            float val = sharedLogits[e];
            if (val > topValues[k - 1]) {
                int insertPos = (int)k - 1;
                while (insertPos > 0 && val > topValues[insertPos - 1]) {
                    topValues[insertPos] = topValues[insertPos - 1];
                    topIndices[insertPos] = topIndices[insertPos - 1];
                    insertPos--;
                }
                topValues[insertPos] = val;
                topIndices[insertPos] = e;
            }
        }
        
        // Softmax over selected Top-K values
        float maxVal = topValues[0];
        float sumExp = 0.0f;
        float exps[32];
        for (uint32_t i = 0; i < k; i++) {
            exps[i] = exp(topValues[i] - maxVal);
            sumExp += exps[i];
        }
        
        float invSum = (sumExp > 0.0f) ? (1.0f / sumExp) : 0.0f;
        
        device uint32_t* tokenOutIndices = outExpertIndices + (tokenIdx * topK);
        device float* tokenOutWeights = outRoutingWeights + (tokenIdx * topK);
        
        for (uint32_t i = 0; i < k; i++) {
            tokenOutIndices[i] = topIndices[i];
            tokenOutWeights[i] = exps[i] * invSum;
        }
    }
}

/// MSL Kernel: Bailing MoE Top-K Router (Ling-3.0-tiny)
/// Computes expert gating logits (z = W_gate * h), un-biased sigmoid scores, adds learned expert_bias for group-limited Top-K (8 groups of 16, top 4 groups selected, top 8 experts chosen),
/// gathers unbiased scores, normalizes across selected experts, and scales by routed_scaling_factor (e.g. 2.5).
kernel void moe_router_bailing_topk_bf16(
    device const ushort* rawBaseBuffer [[buffer(0)]],
    device const float* expertBiasBuffer [[buffer(1)]],
    device const float* inputHiddenState [[buffer(2)]],
    device uint32_t* outExpertIndices [[buffer(3)]],
    device float* outRoutingWeights [[buffer(4)]],
    constant uint64_t& gateWeightOffset [[buffer(5)]],
    constant uint64_t& expertBiasOffset [[buffer(6)]],
    constant uint32_t& hiddenDim [[buffer(7)]],
    constant uint32_t& numExperts [[buffer(8)]],
    constant uint32_t& topK [[buffer(9)]],
    constant uint32_t& nGroup [[buffer(10)]],
    constant uint32_t& topkGroup [[buffer(11)]],
    constant float& routedScalingFactor [[buffer(12)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tokenIdx [[threadgroup_position_in_grid]]
) {
    threadgroup float sharedScores[256];
    threadgroup float sharedRoutingScores[256];

    if (tid < numExperts && tid < 256) {
        uint64_t baseUshortOffset = gateWeightOffset / 2;
        uint64_t rowOffset = baseUshortOffset + ((uint64_t)tid * (uint64_t)hiddenDim);
        device const float* tokenH = inputHiddenState + (tokenIdx * hiddenDim);
        device const ushort* wRow = rawBaseBuffer + rowOffset;

        float sum0 = 0.0f;
        float sum1 = 0.0f;
        uint32_t num4 = hiddenDim / 4;
        for (uint32_t i = 0; i < num4; i++) {
            uint32_t d = i * 4;
            sum0 += bf16_to_fp32(wRow[d + 0]) * tokenH[d + 0];
            sum0 += bf16_to_fp32(wRow[d + 1]) * tokenH[d + 1];
            sum1 += bf16_to_fp32(wRow[d + 2]) * tokenH[d + 2];
            sum1 += bf16_to_fp32(wRow[d + 3]) * tokenH[d + 3];
        }
        float logit = sum0 + sum1;
        float score = 1.0f / (1.0f + exp(-logit));
        float bias = 0.0f;
        if (expertBiasBuffer != nullptr) {
            device const uchar* rawBiasBytes = (device const uchar*)expertBiasBuffer;
            bias = read_f32_unaligned(rawBiasBytes + expertBiasOffset + ((uint64_t)tid * 4));
        }
        sharedScores[tid] = score;
        sharedRoutingScores[tid] = score + bias;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint32_t validExperts = min(numExperts, (uint32_t)256);
        uint32_t ng = max(nGroup, (uint32_t)1);
        uint32_t expPerGroup = validExperts / ng;

        // 1. Compute group scores by summing top-2 per group
        float groupScores[16];
        uint32_t groupIndices[16];
        uint32_t totalGroups = min(ng, (uint32_t)16);

        for (uint32_t g = 0; g < totalGroups; g++) {
            float m0 = -INFINITY;
            float m1 = -INFINITY;
            uint32_t startExp = g * expPerGroup;
            uint32_t endExp = min(startExp + expPerGroup, validExperts);

            for (uint32_t e = startExp; e < endExp; e++) {
                float val = sharedRoutingScores[e];
                if (val > m0) {
                    m1 = m0;
                    m0 = val;
                } else if (val > m1) {
                    m1 = val;
                }
            }
            groupScores[g] = m0 + m1;
            groupIndices[g] = g;
        }

        // Rank groups to pick topkGroup
        uint32_t topGroupsCount = min(topkGroup, totalGroups);
        for (uint32_t i = 0; i < topGroupsCount; i++) {
            for (uint32_t j = i + 1; j < totalGroups; j++) {
                if (groupScores[j] > groupScores[i]) {
                    float tmpS = groupScores[i];
                    groupScores[i] = groupScores[j];
                    groupScores[j] = tmpS;
                    uint32_t tmpI = groupIndices[i];
                    groupIndices[i] = groupIndices[j];
                    groupIndices[j] = tmpI;
                }
            }
        }

        bool groupMask[16] = { false };
        for (uint32_t i = 0; i < topGroupsCount; i++) {
            groupMask[groupIndices[i]] = true;
        }

        // 2. Select top-K experts from masked groups
        uint32_t k = min(topK, (uint32_t)32);
        uint32_t topIndices[32];
        float topRoutingVals[32];
        for (uint32_t i = 0; i < k; i++) {
            topRoutingVals[i] = -INFINITY;
            topIndices[i] = 0;
        }

        for (uint32_t e = 0; e < validExperts; e++) {
            uint32_t g = e / expPerGroup;
            if (g < totalGroups && !groupMask[g]) {
                continue; // Masked out of top-K groups
            }
            float val = sharedRoutingScores[e];
            if (val > topRoutingVals[k - 1]) {
                int insertPos = (int)k - 1;
                while (insertPos > 0 && val > topRoutingVals[insertPos - 1]) {
                    topRoutingVals[insertPos] = topRoutingVals[insertPos - 1];
                    topIndices[insertPos] = topIndices[insertPos - 1];
                    insertPos--;
                }
                topRoutingVals[insertPos] = val;
                topIndices[insertPos] = e;
            }
        }

        // 3. Gather UNBIASED sigmoid scores, normalize, and scale by routedScalingFactor
        float sumWeights = 0.0f;
        float unscaledWeights[32];
        for (uint32_t i = 0; i < k; i++) {
            float s = sharedScores[topIndices[i]];
            unscaledWeights[i] = s;
            sumWeights += s;
        }

        float factor = (sumWeights > 1e-9f) ? (routedScalingFactor / sumWeights) : 0.0f;

        device uint32_t* tokenOutIndices = outExpertIndices + (tokenIdx * topK);
        device float* tokenOutWeights = outRoutingWeights + (tokenIdx * topK);

        for (uint32_t i = 0; i < k; i++) {
            tokenOutIndices[i] = topIndices[i];
            tokenOutWeights[i] = unscaledWeights[i] * factor;
        }
    }
}

/// MSL Kernel: MoE Top-K Router with Q4 (4-bit affine quantized) weights
kernel void moe_router_topk_q4(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const uchar* rawBiasBuffer [[buffer(2)]],
    device const float* inputHiddenState [[buffer(3)]],
    device uint32_t* outExpertIndices [[buffer(4)]],
    device float* outRoutingWeights [[buffer(5)]],
    constant uint64_t& gateWeightOffset [[buffer(6)]],
    constant uint64_t& scaleOffset [[buffer(7)]],
    constant uint64_t& biasOffset [[buffer(8)]],
    constant uint32_t& hiddenDim [[buffer(9)]],
    constant uint32_t& numExperts [[buffer(10)]],
    constant uint32_t& topK [[buffer(11)]],
    constant uint32_t& groupSize [[buffer(12)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tokenIdx [[threadgroup_position_in_grid]]
) {
    threadgroup float sharedLogits[256];
    
    if (tid < numExperts && tid < 256) {
        uint32_t numGroups = hiddenDim / groupSize;
        device const uchar* wRow = rawWeightBuffer + gateWeightOffset + ((uint64_t)tid * (hiddenDim / 8) * 4);
        device const uchar* sRow = rawScaleBuffer + scaleOffset + ((uint64_t)tid * numGroups * 2);
        device const uchar* bRow = rawBiasBuffer + biasOffset + ((uint64_t)tid * numGroups * 2);
        device const float* tokenH = inputHiddenState + (tokenIdx * hiddenDim);
        
        float sum = 0.0f;
        uint32_t numU32 = hiddenDim / 8;
        for (uint32_t i = 0; i < numU32; i++) {
            uint32_t col = i * 8;
            uint32_t gIdx = col / groupSize;
            float scale = read_bf16_unaligned(sRow + gIdx * 2);
            float bias = read_bf16_unaligned(bRow + gIdx * 2);
            uint32_t u32 = read_u32_unaligned(wRow + i * 4);
            
            float x0 = tokenH[col + 0]; float x1 = tokenH[col + 1];
            float x2 = tokenH[col + 2]; float x3 = tokenH[col + 3];
            float x4 = tokenH[col + 4]; float x5 = tokenH[col + 5];
            float x6 = tokenH[col + 6]; float x7 = tokenH[col + 7];
            float xSum = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
            
            float w0 = float(u32 & 0x0F);
            float w1 = float((u32 >> 4) & 0x0F);
            float w2 = float((u32 >> 8) & 0x0F);
            float w3 = float((u32 >> 12) & 0x0F);
            float w4 = float((u32 >> 16) & 0x0F);
            float w5 = float((u32 >> 20) & 0x0F);
            float w6 = float((u32 >> 24) & 0x0F);
            float w7 = float((u32 >> 28) & 0x0F);
            
            float dot = w0*x0 + w1*x1 + w2*x2 + w3*x3 + w4*x4 + w5*x5 + w6*x6 + w7*x7;
            sum += scale * dot + bias * xSum;
        }
        sharedLogits[tid] = sum;
    }
    
    threadgroup_barrier(mem_flags::mem_threadgroup);
    
    if (tid == 0) {
        uint32_t topIndices[32];
        float topValues[32];
        uint32_t k = min(topK, (uint32_t)32);
        
        for (uint32_t i = 0; i < k; i++) {
            topValues[i] = -INFINITY;
            topIndices[i] = 0;
        }
        
        uint32_t validExperts = min(numExperts, (uint32_t)256);
        for (uint32_t e = 0; e < validExperts; e++) {
            float val = sharedLogits[e];
            if (val > topValues[k - 1]) {
                int insertPos = (int)k - 1;
                while (insertPos > 0 && val > topValues[insertPos - 1]) {
                    topValues[insertPos] = topValues[insertPos - 1];
                    topIndices[insertPos] = topIndices[insertPos - 1];
                    insertPos--;
                }
                topValues[insertPos] = val;
                topIndices[insertPos] = e;
            }
        }
        
        float maxVal = topValues[0];
        float sumExp = 0.0f;
        float exps[32];
        for (uint32_t i = 0; i < k; i++) {
            exps[i] = exp(topValues[i] - maxVal);
            sumExp += exps[i];
        }
        
        float invSum = (sumExp > 0.0f) ? (1.0f / sumExp) : 0.0f;
        
        device uint32_t* tokenOutIndices = outExpertIndices + (tokenIdx * topK);
        device float* tokenOutWeights = outRoutingWeights + (tokenIdx * topK);
        
        for (uint32_t i = 0; i < k; i++) {
            tokenOutIndices[i] = topIndices[i];
            tokenOutWeights[i] = exps[i] * invSum;
        }
    }
}

/// MSL Kernel: MoE Top-K Router with Q8 (8-bit affine quantized) weights
kernel void moe_router_topk_q8(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const uchar* rawBiasBuffer [[buffer(2)]],
    device const float* inputHiddenState [[buffer(3)]],
    device uint32_t* outExpertIndices [[buffer(4)]],
    device float* outRoutingWeights [[buffer(5)]],
    constant uint64_t& gateWeightOffset [[buffer(6)]],
    constant uint64_t& scaleOffset [[buffer(7)]],
    constant uint64_t& biasOffset [[buffer(8)]],
    constant uint32_t& hiddenDim [[buffer(9)]],
    constant uint32_t& numExperts [[buffer(10)]],
    constant uint32_t& topK [[buffer(11)]],
    constant uint32_t& groupSize [[buffer(12)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tokenIdx [[threadgroup_position_in_grid]]
) {
    threadgroup float sharedLogits[256];
    
    if (tid < numExperts && tid < 256) {
        uint32_t numGroups = hiddenDim / groupSize;
        device const uchar* wRow = rawWeightBuffer + gateWeightOffset + ((uint64_t)tid * hiddenDim);
        device const uchar* sRow = rawScaleBuffer + scaleOffset + ((uint64_t)tid * numGroups * 2);
        device const uchar* bRow = rawBiasBuffer + biasOffset + ((uint64_t)tid * numGroups * 2);
        device const float* tokenH = inputHiddenState + (tokenIdx * hiddenDim);
        
        float sum = 0.0f;
        for (uint32_t g = 0; g < numGroups; g++) {
            float scale = read_bf16_unaligned(sRow + g * 2);
            float bias = read_bf16_unaligned(bRow + g * 2);
            uint32_t colStart = g * groupSize;
            float groupSum = 0.0f;
            float groupXSum = 0.0f;
            for (uint32_t c = 0; c < groupSize; c++) {
                uint32_t col = colStart + c;
                float x = tokenH[col];
                float w8 = float(wRow[col]);
                groupSum += w8 * x;
                groupXSum += x;
            }
            sum += scale * groupSum + bias * groupXSum;
        }
        sharedLogits[tid] = sum;
    }
    
    threadgroup_barrier(mem_flags::mem_threadgroup);
    
    if (tid == 0) {
        uint32_t topIndices[32];
        float topValues[32];
        uint32_t k = min(topK, (uint32_t)32);
        
        for (uint32_t i = 0; i < k; i++) {
            topValues[i] = -INFINITY;
            topIndices[i] = 0;
        }
        
        uint32_t validExperts = min(numExperts, (uint32_t)256);
        for (uint32_t e = 0; e < validExperts; e++) {
            float val = sharedLogits[e];
            if (val > topValues[k - 1]) {
                int insertPos = (int)k - 1;
                while (insertPos > 0 && val > topValues[insertPos - 1]) {
                    topValues[insertPos] = topValues[insertPos - 1];
                    topIndices[insertPos] = topIndices[insertPos - 1];
                    insertPos--;
                }
                topValues[insertPos] = val;
                topIndices[insertPos] = e;
            }
        }
        
        float maxVal = topValues[0];
        float sumExp = 0.0f;
        float exps[32];
        for (uint32_t i = 0; i < k; i++) {
            exps[i] = exp(topValues[i] - maxVal);
            sumExp += exps[i];
        }
        
        float invSum = (sumExp > 0.0f) ? (1.0f / sumExp) : 0.0f;
        
        device uint32_t* tokenOutIndices = outExpertIndices + (tokenIdx * topK);
        device float* tokenOutWeights = outRoutingWeights + (tokenIdx * topK);
        
        for (uint32_t i = 0; i < k; i++) {
            tokenOutIndices[i] = topIndices[i];
            tokenOutWeights[i] = exps[i] * invSum;
        }
    }
}

/// MSL Kernel: Computes Sigmoid activation for the Shared Expert Gate
kernel void moe_shared_gate_bf16(
    device const ushort* rawBaseBuffer [[buffer(0)]],
    device const float* inputHiddenState [[buffer(1)]],
    device float* outSharedWeight [[buffer(2)]],
    constant uint64_t& gateWeightOffset [[buffer(3)]],
    constant uint32_t& hiddenDim [[buffer(4)]],
    uint tokenIdx [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tid != 0) return;
    
    uint64_t baseUshortOffset = gateWeightOffset / 2;
    device const float* tokenH = inputHiddenState + (tokenIdx * hiddenDim);
    
    float sum = 0.0f;
    for (uint32_t d = 0; d < hiddenDim; d++) {
        float w = bf16_to_fp32(rawBaseBuffer[baseUshortOffset + d]);
        sum += w * tokenH[d];
    }
    
    // Sigmoid: 1 / (1 + exp(-sum))
    float sig = 1.0f / (1.0f + exp(-sum));
    outSharedWeight[tokenIdx] = sig;
}

/// MSL Kernel: Computes Sigmoid activation for the Shared Expert Gate with Q4 weights
kernel void moe_shared_gate_q4(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const uchar* rawBiasBuffer [[buffer(2)]],
    device const float* inputHiddenState [[buffer(3)]],
    device float* outSharedWeight [[buffer(4)]],
    constant uint64_t& gateWeightOffset [[buffer(5)]],
    constant uint64_t& scaleOffset [[buffer(6)]],
    constant uint64_t& biasOffset [[buffer(7)]],
    constant uint32_t& hiddenDim [[buffer(8)]],
    constant uint32_t& groupSize [[buffer(9)]],
    uint tokenIdx [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tid != 0) return;
    
    device const uchar* wRow = rawWeightBuffer + gateWeightOffset;
    device const uchar* sRow = rawScaleBuffer + scaleOffset;
    device const uchar* bRow = rawBiasBuffer + biasOffset;
    device const float* tokenH = inputHiddenState + (tokenIdx * hiddenDim);
    
    float sum = 0.0f;
    uint32_t numU32 = hiddenDim / 8;
    for (uint32_t i = 0; i < numU32; i++) {
        uint32_t col = i * 8;
        uint32_t gIdx = col / groupSize;
        float scale = read_bf16_unaligned(sRow + gIdx * 2);
        float bias = read_bf16_unaligned(bRow + gIdx * 2);
        uint32_t u32 = read_u32_unaligned(wRow + i * 4);
        
        float x0 = tokenH[col + 0]; float x1 = tokenH[col + 1];
        float x2 = tokenH[col + 2]; float x3 = tokenH[col + 3];
        float x4 = tokenH[col + 4]; float x5 = tokenH[col + 5];
        float x6 = tokenH[col + 6]; float x7 = tokenH[col + 7];
        float xSum = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
        
        float w0 = float(u32 & 0x0F);
        float w1 = float((u32 >> 4) & 0x0F);
        float w2 = float((u32 >> 8) & 0x0F);
        float w3 = float((u32 >> 12) & 0x0F);
        float w4 = float((u32 >> 16) & 0x0F);
        float w5 = float((u32 >> 20) & 0x0F);
        float w6 = float((u32 >> 24) & 0x0F);
        float w7 = float((u32 >> 28) & 0x0F);
        
        float dot = (w0 * x0) + (w1 * x1) + (w2 * x2) + (w3 * x3) +
                    (w4 * x4) + (w5 * x5) + (w6 * x6) + (w7 * x7);
        sum += (scale * dot) + (bias * xSum);
    }
    
    outSharedWeight[tokenIdx] = 1.0f / (1.0f + exp(-sum));
}

/// MSL Kernel: Computes Sigmoid activation for the Shared Expert Gate with Q8 weights
kernel void moe_shared_gate_q8(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const uchar* rawBiasBuffer [[buffer(2)]],
    device const float* inputHiddenState [[buffer(3)]],
    device float* outSharedWeight [[buffer(4)]],
    constant uint64_t& gateWeightOffset [[buffer(5)]],
    constant uint64_t& scaleOffset [[buffer(6)]],
    constant uint64_t& biasOffset [[buffer(7)]],
    constant uint32_t& hiddenDim [[buffer(8)]],
    constant uint32_t& groupSize [[buffer(9)]],
    uint tokenIdx [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tid != 0) return;
    
    device const uchar* wRow = rawWeightBuffer + gateWeightOffset;
    device const uchar* sRow = rawScaleBuffer + scaleOffset;
    device const uchar* bRow = rawBiasBuffer + biasOffset;
    device const float* tokenH = inputHiddenState + (tokenIdx * hiddenDim);
    
    float sum = 0.0f;
    uint32_t numGroups = hiddenDim / groupSize;
    for (uint32_t g = 0; g < numGroups; g++) {
        float scale = read_bf16_unaligned(sRow + g * 2);
        float bias = read_bf16_unaligned(bRow + g * 2);
        uint32_t colStart = g * groupSize;
        float groupSum = 0.0f;
        float groupXSum = 0.0f;
        for (uint32_t c = 0; c < groupSize; c++) {
            uint32_t col = colStart + c;
            float x = tokenH[col];
            float w8 = float(wRow[col]);
            groupSum += w8 * x;
            groupXSum += x;
        }
        sum += (scale * groupSum) + (bias * groupXSum);
    }
    
    outSharedWeight[tokenIdx] = 1.0f / (1.0f + exp(-sum));
}

/// MSL Kernel: Zeros a float buffer in GPU memory (supports 1D and 2D grids)
kernel void clear_vector_f32(
    device float* buffer [[buffer(0)]],
    uint2 id [[thread_position_in_grid]],
    uint2 grid_dim [[threads_per_grid]]
) {
    uint64_t idx = (uint64_t)id.y * (uint64_t)grid_dim.x + (uint64_t)id.x;
    buffer[idx] = 0.0f;
}

/// MSL Kernel: Fused Per-Channel FP8 (E4M3FN with BF16 row scale) SwiGLU Gate & Up Projections
kernel void fp8_swiglu_gate_up(
    device const uchar* rawGateBuffer [[buffer(0)]],
    device const uchar* rawUpBuffer [[buffer(1)]],
    device const float* inputVector [[buffer(2)]],
    device float* intermediateOutput [[buffer(3)]],
    device const ushort* rawGateScaleBuffer [[buffer(4)]],
    device const ushort* rawUpScaleBuffer [[buffer(5)]],
    constant uint64_t& gateWeightOffset [[buffer(6)]],
    constant uint64_t& gateScaleOffset [[buffer(7)]],
    constant uint64_t& upWeightOffset [[buffer(8)]],
    constant uint64_t& upScaleOffset [[buffer(9)]],
    constant uint32_t& hiddenDim [[buffer(10)]],
    constant uint32_t& intermediateDim [[buffer(11)]],
    uint r [[thread_position_in_grid]]
) {
    if (r >= intermediateDim) return;

    // 1. Fetch BF16 per-row scale
    float gateScale = bf16_to_fp32(rawGateScaleBuffer[(gateScaleOffset / 2) + r]);
    float upScale   = bf16_to_fp32(rawUpScaleBuffer[(upScaleOffset / 2) + r]);

    // 2. Vectorized dot products over hiddenDim in chunks of 8
    device const uchar* gRow = rawGateBuffer + gateWeightOffset + ((uint64_t)r * hiddenDim);
    device const uchar* uRow = rawUpBuffer + upWeightOffset + ((uint64_t)r * hiddenDim);

    float gate_dot0 = 0.0f;
    float gate_dot1 = 0.0f;
    float up_dot0   = 0.0f;
    float up_dot1   = 0.0f;

    uint32_t num8 = hiddenDim / 8;
    for (uint32_t i = 0; i < num8; i++) {
        uint32_t baseD = i * 8;
        uchar4 g4_0 = *(device const uchar4*)(gRow + baseD);
        uchar4 g4_1 = *(device const uchar4*)(gRow + baseD + 4);
        uchar4 u4_0 = *(device const uchar4*)(uRow + baseD);
        uchar4 u4_1 = *(device const uchar4*)(uRow + baseD + 4);
        float4 in4_0 = *(device const float4*)(inputVector + baseD);
        float4 in4_1 = *(device const float4*)(inputVector + baseD + 4);

        gate_dot0 += (unpack_e4m3(g4_0.x) * in4_0.x) + (unpack_e4m3(g4_0.y) * in4_0.y) +
                     (unpack_e4m3(g4_1.x) * in4_1.x) + (unpack_e4m3(g4_1.y) * in4_1.y);
        gate_dot1 += (unpack_e4m3(g4_0.z) * in4_0.z) + (unpack_e4m3(g4_0.w) * in4_0.w) +
                     (unpack_e4m3(g4_1.z) * in4_1.z) + (unpack_e4m3(g4_1.w) * in4_1.w);

        up_dot0 += (unpack_e4m3(u4_0.x) * in4_0.x) + (unpack_e4m3(u4_0.y) * in4_0.y) +
                   (unpack_e4m3(u4_1.x) * in4_1.x) + (unpack_e4m3(u4_1.y) * in4_1.y);
        up_dot1 += (unpack_e4m3(u4_0.z) * in4_0.z) + (unpack_e4m3(u4_0.w) * in4_0.w) +
                   (unpack_e4m3(u4_1.z) * in4_1.z) + (unpack_e4m3(u4_1.w) * in4_1.w);
    }

    float finalGate = (gate_dot0 + gate_dot1) * gateScale;
    float finalUp   = (up_dot0 + up_dot1) * upScale;

    // 3. SwiGLU activation: silu(gate) * up
    float silu_gate = finalGate / (1.0f + exp(-finalGate));
    intermediateOutput[r] = silu_gate * finalUp;
}

/// MSL Kernel: Per-Channel FP8 Down-Projection with Weighted Accumulation
kernel void fp8_down_proj_accumulate(
    device const uchar* rawDownBuffer [[buffer(0)]],
    device const float* intermediateVector [[buffer(1)]],
    device float* outputAccumulator [[buffer(2)]],
    device const ushort* rawDownScaleBuffer [[buffer(3)]],
    constant uint64_t& downWeightOffset [[buffer(4)]],
    constant uint64_t& downScaleOffset [[buffer(5)]],
    constant uint32_t& intermediateDim [[buffer(6)]],
    constant uint32_t& hiddenDim [[buffer(7)]],
    constant float& routingWeight [[buffer(8)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= hiddenDim) return;

    // 1. Fetch BF16 per-row scale
    float downScale = bf16_to_fp32(rawDownScaleBuffer[(downScaleOffset / 2) + d]);

    // 2. Vectorized dot product over intermediateDim in chunks of 8
    device const uchar* dRow = rawDownBuffer + downWeightOffset + ((uint64_t)d * intermediateDim);

    float down_dot0 = 0.0f;
    float down_dot1 = 0.0f;
    uint32_t num8 = intermediateDim / 8;
    for (uint32_t i = 0; i < num8; i++) {
        uint32_t baseI = i * 8;
        uchar4 d4_0 = *(device const uchar4*)(dRow + baseI);
        uchar4 d4_1 = *(device const uchar4*)(dRow + baseI + 4);
        float4 in4_0 = *(device const float4*)(intermediateVector + baseI);
        float4 in4_1 = *(device const float4*)(intermediateVector + baseI + 4);

        down_dot0 += (unpack_e4m3(d4_0.x) * in4_0.x) + (unpack_e4m3(d4_0.y) * in4_0.y) +
                     (unpack_e4m3(d4_1.x) * in4_1.x) + (unpack_e4m3(d4_1.y) * in4_1.y);
        down_dot1 += (unpack_e4m3(d4_0.z) * in4_0.z) + (unpack_e4m3(d4_0.w) * in4_0.w) +
                     (unpack_e4m3(d4_1.z) * in4_1.z) + (unpack_e4m3(d4_1.w) * in4_1.w);
    }

    float finalDown = (down_dot0 + down_dot1) * downScale;
    outputAccumulator[d] += routingWeight * finalDown;
}

/// MSL Kernel: General Per-Channel FP8 GEMV (out = (W_fp8 * in) * scale_bf16)
/// Supports 2D batched grid (outDim, batchSize, 1)
kernel void fp8_gemv(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const float* inputVector [[buffer(1)]],
    device float* outputVector [[buffer(2)]],
    device const ushort* rawScaleBuffer [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint row = pos.x;
    uint tokenIdx = pos.y;
    if (row >= outDim) return;

    float rowScale = bf16_to_fp32(rawScaleBuffer[(scaleOffset / 2) + row]);
    device const uchar* rPtr = rawWeightBuffer + weightOffset + ((uint64_t)row * inDim);
    device const float* inPtr = inputVector + ((uint64_t)tokenIdx * inDim);

    float dot0 = 0.0f;
    float dot1 = 0.0f;
    uint32_t num4 = inDim / 4;
    for (uint32_t i = 0; i < num4; i++) {
        uint32_t base = i * 4;
        uchar4 w4 = *(device const uchar4*)(rPtr + base);
        float4 in4 = *(device const float4*)(inPtr + base);
        dot0 += (unpack_e4m3(w4.x) * in4.x) + (unpack_e4m3(w4.y) * in4.y);
        dot1 += (unpack_e4m3(w4.z) * in4.z) + (unpack_e4m3(w4.w) * in4.w);
    }

    outputVector[((uint64_t)tokenIdx * outDim) + row] = (dot0 + dot1) * rowScale;
}

/// MSL Kernel: 32-Thread SIMDgroup Cooperative FP8 GEMV (out = (W_fp8 * in) * scale_bf16)
/// Supports 2D batched grid (outDim, batchSize, 1) with threadgroup (32, 1, 1)
kernel void fp8_gemv_simd(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const float* inputVector [[buffer(1)]],
    device float* outputVector [[buffer(2)]],
    device const ushort* rawScaleBuffer [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint row = tgPos.x;
    uint tokenIdx = tgPos.y;
    if (row >= outDim) return;

    float rowScale = bf16_to_fp32(rawScaleBuffer[(scaleOffset / 2) + row]);
    device const uchar* rPtr = rawWeightBuffer + weightOffset + ((uint64_t)row * inDim);
    device const float* inPtr = inputVector + ((uint64_t)tokenIdx * inDim);

    float threadDot = 0.0f;
    uint32_t num8 = inDim / 8;

    for (uint32_t c = laneId; c < num8; c += 32) {
        uint32_t base = c * 8;
        uchar4 w4_0 = *(device const uchar4*)(rPtr + base);
        uchar4 w4_1 = *(device const uchar4*)(rPtr + base + 4);
        float4 in4_0 = *(device const float4*)(inPtr + base);
        float4 in4_1 = *(device const float4*)(inPtr + base + 4);

        threadDot += (unpack_e4m3(w4_0.x) * in4_0.x) + (unpack_e4m3(w4_0.y) * in4_0.y) +
                     (unpack_e4m3(w4_1.x) * in4_1.x) + (unpack_e4m3(w4_1.y) * in4_1.y) +
                     (unpack_e4m3(w4_0.z) * in4_0.z) + (unpack_e4m3(w4_0.w) * in4_0.w) +
                     (unpack_e4m3(w4_1.z) * in4_1.z) + (unpack_e4m3(w4_1.w) * in4_1.w);
    }

    float totalDot = simd_sum(threadDot);
    if (laneId == 0) {
        outputVector[((uint64_t)tokenIdx * outDim) + row] = totalDot * rowScale;
    }
}

/// MSL Kernel: 2D 128x128 Block-Scaled FP8 GEMV (out = (W_fp8 * in) * scale_bf16)
/// Supports 2D batched grid (outDim, batchSize, 1)
kernel void fp8_block_gemv(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const float* inputVector [[buffer(1)]],
    device float* outputVector [[buffer(2)]],
    device const ushort* rawScaleBuffer [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint row = pos.x;
    uint tokenIdx = pos.y;
    if (row >= outDim) return;

    uint32_t numBlocksK = inDim / 128;
    uint32_t blockR = row / 128;
    uint32_t scaleRowBase = blockR * numBlocksK;

    device const uchar* rPtr = rawWeightBuffer + weightOffset + ((uint64_t)row * inDim);
    device const float* inPtr = inputVector + ((uint64_t)tokenIdx * inDim);

    float total = 0.0f;
    for (uint32_t bk = 0; bk < numBlocksK; bk++) {
        float bScale = bf16_to_fp32(rawScaleBuffer[(scaleOffset / 2) + scaleRowBase + bk]);
        float blockDot = 0.0f;
        uint32_t baseK = bk * 128;
        for (uint32_t i = 0; i < 32; i++) {
            uint32_t base = baseK + (i * 4);
            uchar4 w4 = *(device const uchar4*)(rPtr + base);
            float4 in4 = *(device const float4*)(inPtr + base);
            blockDot += (unpack_e4m3(w4.x) * in4.x) + (unpack_e4m3(w4.y) * in4.y) +
                        (unpack_e4m3(w4.z) * in4.z) + (unpack_e4m3(w4.w) * in4.w);
        }
        total += blockDot * bScale;
    }

    outputVector[((uint64_t)tokenIdx * outDim) + row] = total;
}

/// MSL Kernel: 32-Thread SIMDgroup Cooperative 2D 128x128 Block-Scaled FP8 GEMV
kernel void fp8_block_gemv_simd(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const float* inputVector [[buffer(1)]],
    device float* outputVector [[buffer(2)]],
    device const ushort* rawScaleBuffer [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint row = tgPos.x;
    uint tokenIdx = tgPos.y;
    if (row >= outDim) return;

    uint32_t numBlocksK = inDim / 128;
    uint32_t blockR = row / 128;
    uint32_t scaleRowBase = blockR * numBlocksK;

    device const uchar* rPtr = rawWeightBuffer + weightOffset + ((uint64_t)row * inDim);
    device const float* inPtr = inputVector + ((uint64_t)tokenIdx * inDim);

    float threadDot = 0.0f;
    for (uint32_t baseD = laneId * 8; baseD < inDim; baseD += 32 * 8) {
        uint32_t bk = baseD / 128;
        float bScale = bf16_to_fp32(rawScaleBuffer[(scaleOffset / 2) + scaleRowBase + bk]);

        uchar4 w4_0 = *(device const uchar4*)(rPtr + baseD);
        uchar4 w4_1 = *(device const uchar4*)(rPtr + baseD + 4);
        float4 in4_0 = *(device const float4*)(inPtr + baseD);
        float4 in4_1 = *(device const float4*)(inPtr + baseD + 4);

        float chunk = (unpack_e4m3(w4_0.x) * in4_0.x) + (unpack_e4m3(w4_0.y) * in4_0.y) +
                      (unpack_e4m3(w4_1.x) * in4_1.x) + (unpack_e4m3(w4_1.y) * in4_1.y) +
                      (unpack_e4m3(w4_0.z) * in4_0.z) + (unpack_e4m3(w4_0.w) * in4_0.w) +
                      (unpack_e4m3(w4_1.z) * in4_1.z) + (unpack_e4m3(w4_1.w) * in4_1.w);

        threadDot += chunk * bScale;
    }

    float totalDot = simd_sum(threadDot);
    if (laneId == 0) {
        outputVector[((uint64_t)tokenIdx * outDim) + row] = totalDot;
    }
}

/// MSL Kernel: Fused BF16 SwiGLU Gate & Up Projections
kernel void bf16_swiglu_gate_up(
    device const ushort* rawGateBuffer [[buffer(0)]],
    device const ushort* rawUpBuffer [[buffer(1)]],
    device const float* inputVector [[buffer(2)]],
    device float* intermediateOutput [[buffer(3)]],
    constant uint64_t& gateWeightOffset [[buffer(4)]],
    constant uint64_t& upWeightOffset [[buffer(5)]],
    constant uint32_t& hiddenDim [[buffer(6)]],
    constant uint32_t& intermediateDim [[buffer(7)]],
    uint r [[thread_position_in_grid]]
) {
    if (r >= intermediateDim) return;

    uint64_t gateRowStart = (gateWeightOffset / 2) + ((uint64_t)r * hiddenDim);
    uint64_t upRowStart   = (upWeightOffset / 2) + ((uint64_t)r * hiddenDim);

    float gate_dot = 0.0f;
    float up_dot   = 0.0f;

    uint32_t num4 = hiddenDim / 4;
    for (uint32_t i = 0; i < num4; i++) {
        uint32_t d = i * 4;
        gate_dot += bf16_to_fp32(rawGateBuffer[gateRowStart + d + 0]) * inputVector[d + 0];
        gate_dot += bf16_to_fp32(rawGateBuffer[gateRowStart + d + 1]) * inputVector[d + 1];
        gate_dot += bf16_to_fp32(rawGateBuffer[gateRowStart + d + 2]) * inputVector[d + 2];
        gate_dot += bf16_to_fp32(rawGateBuffer[gateRowStart + d + 3]) * inputVector[d + 3];

        up_dot += bf16_to_fp32(rawUpBuffer[upRowStart + d + 0]) * inputVector[d + 0];
        up_dot += bf16_to_fp32(rawUpBuffer[upRowStart + d + 1]) * inputVector[d + 1];
        up_dot += bf16_to_fp32(rawUpBuffer[upRowStart + d + 2]) * inputVector[d + 2];
        up_dot += bf16_to_fp32(rawUpBuffer[upRowStart + d + 3]) * inputVector[d + 3];
    }

    float silu_gate = gate_dot / (1.0f + exp(-gate_dot));
    intermediateOutput[r] = silu_gate * up_dot;
}

static inline float erf_approx(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    x = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * x);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-x * x);
    return sign * y;
}

/// MSL Kernel: Fused BF16 GeGLU Gate & Up Projections (Spark 2.5: exact GeLU activation)
kernel void bf16_gelu_gate_up(
    device const ushort* rawGateBuffer [[buffer(0)]],
    device const ushort* rawUpBuffer [[buffer(1)]],
    device const float* inputVector [[buffer(2)]],
    device float* intermediateOutput [[buffer(3)]],
    constant uint64_t& gateWeightOffset [[buffer(4)]],
    constant uint64_t& upWeightOffset [[buffer(5)]],
    constant uint32_t& hiddenDim [[buffer(6)]],
    constant uint32_t& intermediateDim [[buffer(7)]],
    uint r [[thread_position_in_grid]]
) {
    if (r >= intermediateDim) return;

    uint64_t gateRowStart = (gateWeightOffset / 2) + ((uint64_t)r * hiddenDim);
    uint64_t upRowStart   = (upWeightOffset / 2) + ((uint64_t)r * hiddenDim);

    float gate_dot = 0.0f;
    float up_dot   = 0.0f;

    uint32_t num4 = hiddenDim / 4;
    for (uint32_t i = 0; i < num4; i++) {
        uint32_t d = i * 4;
        gate_dot += bf16_to_fp32(rawGateBuffer[gateRowStart + d + 0]) * inputVector[d + 0];
        gate_dot += bf16_to_fp32(rawGateBuffer[gateRowStart + d + 1]) * inputVector[d + 1];
        gate_dot += bf16_to_fp32(rawGateBuffer[gateRowStart + d + 2]) * inputVector[d + 2];
        gate_dot += bf16_to_fp32(rawGateBuffer[gateRowStart + d + 3]) * inputVector[d + 3];

        up_dot += bf16_to_fp32(rawUpBuffer[upRowStart + d + 0]) * inputVector[d + 0];
        up_dot += bf16_to_fp32(rawUpBuffer[upRowStart + d + 1]) * inputVector[d + 1];
        up_dot += bf16_to_fp32(rawUpBuffer[upRowStart + d + 2]) * inputVector[d + 2];
        up_dot += bf16_to_fp32(rawUpBuffer[upRowStart + d + 3]) * inputVector[d + 3];
    }

    float gelu_gate = 0.5f * gate_dot * (1.0f + erf_approx(gate_dot * 0.70710678118654752440f));
    intermediateOutput[r] = gelu_gate * up_dot;
}

/// MSL Kernel: BF16 Down-Projection with Weighted Accumulation
kernel void bf16_down_proj_accumulate(
    device const ushort* rawDownBuffer [[buffer(0)]],
    device const float* intermediateVector [[buffer(1)]],
    device float* outputAccumulator [[buffer(2)]],
    constant uint64_t& downWeightOffset [[buffer(3)]],
    constant uint32_t& intermediateDim [[buffer(4)]],
    constant uint32_t& hiddenDim [[buffer(5)]],
    constant float& routingWeight [[buffer(6)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= hiddenDim) return;

    uint64_t downRowStart = (downWeightOffset / 2) + ((uint64_t)d * intermediateDim);
    float down_dot = 0.0f;

    uint32_t num4 = intermediateDim / 4;
    for (uint32_t i = 0; i < num4; i++) {
        uint32_t idx = i * 4;
        down_dot += bf16_to_fp32(rawDownBuffer[downRowStart + idx + 0]) * intermediateVector[idx + 0];
        down_dot += bf16_to_fp32(rawDownBuffer[downRowStart + idx + 1]) * intermediateVector[idx + 1];
        down_dot += bf16_to_fp32(rawDownBuffer[downRowStart + idx + 2]) * intermediateVector[idx + 2];
        down_dot += bf16_to_fp32(rawDownBuffer[downRowStart + idx + 3]) * intermediateVector[idx + 3];
    }

    outputAccumulator[d] += routingWeight * down_dot;
}

// =============================================================================
// MARK: - RMSNorm, Vector Addition & GEMV Compute Kernels
// =============================================================================

/// Helper: 2-Tier SIMD Reduction across threadgroup for Sum of Squares
/// The maximum of `localMax` across a threadgroup, broadcast to every thread.
///
/// The sibling of the sum above, and NOT interchangeable with it: a
/// quantization scale taken from a SUM of the threads' maxima is a multiple of
/// the block's largest value (slice 57's first cut, which produced scales four
/// to sixteen exponents too large and codes that were the host's divided by the
/// same factor). Same barriers as the sum helper, for the same reason.
inline float threadgroup_reduce_max(float localMax, threadgroup float* sharedWarpSums, uint tid, uint tgSize) {
    float warpMax = simd_max(localMax);
    uint warpIdx = tid / 32;
    uint laneIdx = tid % 32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (laneIdx == 0) {
        sharedWarpSums[warpIdx] = warpMax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint numWarps = (tgSize + 31) / 32;
    if (warpIdx == 0) {
        float myWarpValue = (laneIdx < numWarps) ? sharedWarpSums[laneIdx] : -INFINITY;
        float totalMax = simd_max(myWarpValue);
        if (laneIdx == 0) {
            sharedWarpSums[0] = totalMax;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sharedWarpSums[0];
}

inline float threadgroup_reduce_sum(float localSum, threadgroup float* sharedWarpSums, uint tid, uint tgSize) {
    float warpSum = simd_sum(localSum);
    uint warpIdx = tid / 32;
    uint laneIdx = tid % 32;

    // Every thread READS `sharedWarpSums[0]` at the end of this helper, so a caller
    // that runs two reductions back to back needs the read protected from the next
    // call's write. The trailing barrier alone does not do it: it orders this
    // call's write before every thread passes, but nothing then stops a fast thread
    // from writing the NEXT call's partials while a slow thread is still reading
    // this call's result. The Engram gate calls this three times in a row
    // (`streamSquares`, `keySquares`, `dot`) and was the only site that did, which
    // is what made a 576-position prefill disagree with itself: `Benchmarks/
    // PERF_FINDINGS.md`, "DSV4.1 #30" for the defect and "#31" for the fix.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (laneIdx == 0) {
        sharedWarpSums[warpIdx] = warpSum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint numWarps = (tgSize + 31) / 32;
    if (warpIdx == 0) {
        float myWarpVal = (laneIdx < numWarps) ? sharedWarpSums[laneIdx] : 0.0f;
        float totalSum = simd_sum(myWarpVal);
        if (laneIdx == 0) {
            sharedWarpSums[0] = totalSum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sharedWarpSums[0];
}

/// MSL Kernel: RMSNorm with BF16 Scale Factors (128-bit Vectorized & SIMD Warp Reduced)
/// Supports batched grid (P, 1, 1) threadgroups
kernel void rmsnorm_bf16(
    device const float* inVector [[buffer(0)]],
    device const uchar* gammaBuffer [[buffer(1)]],
    device float* outVector [[buffer(2)]],
    constant uint64_t& gammaOffset [[buffer(3)]],
    constant uint32_t& dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    threadgroup float* sharedWarpSums [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint tgIdx [[threadgroup_position_in_grid]]
) {
    uint dimVec4 = dim / 4;
    device const float4* inVec4 = (device const float4*)(inVector + ((uint64_t)tgIdx * dim));
    device const float* inVec = inVector + ((uint64_t)tgIdx * dim);
    float localSum = 0.0f;

    for (uint i = tid; i < dimVec4; i += tgSize) {
        float4 v = inVec4[i];
        localSum += dot(v, v);
    }
    for (uint i = dimVec4 * 4 + tid; i < dim; i += tgSize) {
        float v = inVec[i];
        localSum += v * v;
    }

    float totalSum = threadgroup_reduce_sum(localSum, sharedWarpSums, tid, tgSize);
    float meanSquare = totalSum / (float)dim;
    float invRms = rsqrt(meanSquare + eps);

    device float4* outVec4 = (device float4*)(outVector + ((uint64_t)tgIdx * dim));
    device float* outVec = outVector + ((uint64_t)tgIdx * dim);

    for (uint i = tid; i < dimVec4; i += tgSize) {
        float4 v = inVec4[i];
        uint64_t byteOff = gammaOffset + ((uint64_t)i * 4 * 2);
        float g0 = read_bf16_unaligned(gammaBuffer + byteOff + 0);
        float g1 = read_bf16_unaligned(gammaBuffer + byteOff + 2);
        float g2 = read_bf16_unaligned(gammaBuffer + byteOff + 4);
        float g3 = read_bf16_unaligned(gammaBuffer + byteOff + 6);
        float4 gamma = float4(g0, g1, g2, g3);
        outVec4[i] = v * invRms * gamma;
    }
    for (uint i = dimVec4 * 4 + tid; i < dim; i += tgSize) {
        float gamma = read_bf16_unaligned(gammaBuffer + gammaOffset + ((uint64_t)i * 2));
        outVec[i] = inVec[i] * invRms * gamma;
    }
}

/// MSL Kernel: RMSNorm with F16 (IEEE 754 half) Scale Factors (128-bit Vectorized & SIMD Warp Reduced)
kernel void rmsnorm_f16(
    device const float* inVector [[buffer(0)]],
    device const uchar* gammaBuffer [[buffer(1)]],
    device float* outVector [[buffer(2)]],
    constant uint64_t& gammaOffset [[buffer(3)]],
    constant uint32_t& dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    threadgroup float* sharedWarpSums [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint tgIdx [[threadgroup_position_in_grid]]
) {
    uint dimVec4 = dim / 4;
    device const float4* inVec4 = (device const float4*)(inVector + ((uint64_t)tgIdx * dim));
    device const float* inVec = inVector + ((uint64_t)tgIdx * dim);
    float localSum = 0.0f;

    for (uint i = tid; i < dimVec4; i += tgSize) {
        float4 v = inVec4[i];
        localSum += dot(v, v);
    }
    for (uint i = dimVec4 * 4 + tid; i < dim; i += tgSize) {
        float v = inVec[i];
        localSum += v * v;
    }

    float totalSum = threadgroup_reduce_sum(localSum, sharedWarpSums, tid, tgSize);
    float meanSquare = totalSum / (float)dim;
    float invRms = rsqrt(meanSquare + eps);

    device float4* outVec4 = (device float4*)(outVector + ((uint64_t)tgIdx * dim));
    device float* outVec = outVector + ((uint64_t)tgIdx * dim);

    for (uint i = tid; i < dimVec4; i += tgSize) {
        float4 v = inVec4[i];
        uint64_t byteOff = gammaOffset + ((uint64_t)i * 4 * 2);
        float g0 = read_f16_unaligned(gammaBuffer + byteOff + 0);
        float g1 = read_f16_unaligned(gammaBuffer + byteOff + 2);
        float g2 = read_f16_unaligned(gammaBuffer + byteOff + 4);
        float g3 = read_f16_unaligned(gammaBuffer + byteOff + 6);
        float4 gamma = float4(g0, g1, g2, g3);
        outVec4[i] = v * invRms * gamma;
    }
    for (uint i = dimVec4 * 4 + tid; i < dim; i += tgSize) {
        float gamma = read_f16_unaligned(gammaBuffer + gammaOffset + ((uint64_t)i * 2));
        outVec[i] = inVec[i] * invRms * gamma;
    }
}

/// MSL Kernel: RMSNorm with BF16 Scale Factors (1.0 + gamma offset, for Qwen 3.5 / Ornith / Gemma)
kernel void rmsnorm_offset_bf16(
    device const float* inVector [[buffer(0)]],
    device const uchar* gammaBuffer [[buffer(1)]],
    device float* outVector [[buffer(2)]],
    constant uint64_t& gammaOffset [[buffer(3)]],
    constant uint32_t& dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    threadgroup float* sharedWarpSums [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint tgIdx [[threadgroup_position_in_grid]]
) {
    uint dimVec4 = dim / 4;
    device const float4* inVec4 = (device const float4*)(inVector + ((uint64_t)tgIdx * dim));
    device const float* inVec = inVector + ((uint64_t)tgIdx * dim);
    float localSum = 0.0f;

    for (uint i = tid; i < dimVec4; i += tgSize) {
        float4 v = inVec4[i];
        localSum += dot(v, v);
    }
    for (uint i = dimVec4 * 4 + tid; i < dim; i += tgSize) {
        float v = inVec[i];
        localSum += v * v;
    }

    float totalSum = threadgroup_reduce_sum(localSum, sharedWarpSums, tid, tgSize);
    float meanSquare = totalSum / (float)dim;
    float invRms = rsqrt(meanSquare + eps);

    device float4* outVec4 = (device float4*)(outVector + ((uint64_t)tgIdx * dim));
    device float* outVec = outVector + ((uint64_t)tgIdx * dim);

    for (uint i = tid; i < dimVec4; i += tgSize) {
        float4 v = inVec4[i];
        uint64_t byteOff = gammaOffset + ((uint64_t)i * 4 * 2);
        float g0 = read_bf16_unaligned(gammaBuffer + byteOff + 0);
        float g1 = read_bf16_unaligned(gammaBuffer + byteOff + 2);
        float g2 = read_bf16_unaligned(gammaBuffer + byteOff + 4);
        float g3 = read_bf16_unaligned(gammaBuffer + byteOff + 6);
        float4 gamma = float4(g0, g1, g2, g3);
        outVec4[i] = v * invRms * (1.0f + gamma);
    }
    for (uint i = dimVec4 * 4 + tid; i < dim; i += tgSize) {
        float gamma = read_bf16_unaligned(gammaBuffer + gammaOffset + ((uint64_t)i * 2));
        outVec[i] = inVec[i] * invRms * (1.0f + gamma);
    }
}

/// MSL Kernel: RMSNorm with F16 Scale Factors (1.0 + gamma offset, for Qwen 3.5 / Ornith / Gemma)
kernel void rmsnorm_offset_f16(
    device const float* inVector [[buffer(0)]],
    device const uchar* gammaBuffer [[buffer(1)]],
    device float* outVector [[buffer(2)]],
    constant uint64_t& gammaOffset [[buffer(3)]],
    constant uint32_t& dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    threadgroup float* sharedWarpSums [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint tgIdx [[threadgroup_position_in_grid]]
) {
    uint dimVec4 = dim / 4;
    device const float4* inVec4 = (device const float4*)(inVector + ((uint64_t)tgIdx * dim));
    device const float* inVec = inVector + ((uint64_t)tgIdx * dim);
    float localSum = 0.0f;

    for (uint i = tid; i < dimVec4; i += tgSize) {
        float4 v = inVec4[i];
        localSum += dot(v, v);
    }
    for (uint i = dimVec4 * 4 + tid; i < dim; i += tgSize) {
        float v = inVec[i];
        localSum += v * v;
    }

    float totalSum = threadgroup_reduce_sum(localSum, sharedWarpSums, tid, tgSize);
    float meanSquare = totalSum / (float)dim;
    float invRms = rsqrt(meanSquare + eps);

    device float4* outVec4 = (device float4*)(outVector + ((uint64_t)tgIdx * dim));
    device float* outVec = outVector + ((uint64_t)tgIdx * dim);

    for (uint i = tid; i < dimVec4; i += tgSize) {
        float4 v = inVec4[i];
        uint64_t byteOff = gammaOffset + ((uint64_t)i * 4 * 2);
        float g0 = read_f16_unaligned(gammaBuffer + byteOff + 0);
        float g1 = read_f16_unaligned(gammaBuffer + byteOff + 2);
        float g2 = read_f16_unaligned(gammaBuffer + byteOff + 4);
        float g3 = read_f16_unaligned(gammaBuffer + byteOff + 6);
        float4 gamma = float4(g0, g1, g2, g3);
        outVec4[i] = v * invRms * (1.0f + gamma);
    }
    for (uint i = dimVec4 * 4 + tid; i < dim; i += tgSize) {
        float gamma = read_f16_unaligned(gammaBuffer + gammaOffset + ((uint64_t)i * 2));
        outVec[i] = inVec[i] * invRms * (1.0f + gamma);
    }
}

/// MSL Kernel: Parallel Element-Wise Vector Addition (Residual Connection)
/// Supports 2D batched grid (dim, batchSize, 1)
kernel void vector_add_f32(
    device const float* aVector [[buffer(0)]],
    device const float* bVector [[buffer(1)]],
    device float* outVector [[buffer(2)]],
    constant uint32_t& dim [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint d = pos.x;
    uint tokenIdx = pos.y;
    if (d >= dim) return;
    outVector[((uint64_t)tokenIdx * dim) + d] = aVector[((uint64_t)tokenIdx * dim) + d] + bVector[((uint64_t)tokenIdx * dim) + d];
}

/// MSL Kernel: General MXFP8 Matrix-Vector GEMV (out = W * x)
/// Supports 2D batched grid (outDim, batchSize, 1)
kernel void mxfp8_gemv(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const float* inputVector [[buffer(1)]],
    device float* outputVector [[buffer(2)]],
    device const uchar* rawScaleBuffer [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint row = pos.x;
    uint tokenIdx = pos.y;
    if (row >= outDim) return;

    uint32_t blocksPerRow = inDim / 32;
    uint64_t rowWeightStart = weightOffset + ((uint64_t)row * inDim);
    uint64_t rowScaleStart  = scaleOffset  + ((uint64_t)row * blocksPerRow);
    device const float* inPtr = inputVector + ((uint64_t)tokenIdx * inDim);

    float sum = 0.0f;
    for (uint32_t b = 0; b < blocksPerRow; b++) {
        uint8_t scaleByte = rawScaleBuffer[rowScaleStart + b];
        int scaleExp = (int)scaleByte - 127;
        float scale = exp2((float)scaleExp);

        uint64_t blkStart = rowWeightStart + ((uint64_t)b * 32);
        uint32_t inStart = b * 32;

        for (uint32_t i = 0; i < 32; i++) {
            uint8_t byteVal = rawWeightBuffer[blkStart + i];
            float w = unpack_e4m3(byteVal) * scale;
            sum += w * inPtr[inStart + i];
        }
    }

    outputVector[((uint64_t)tokenIdx * outDim) + row] = sum;
}

/// MSL Kernel: Fused MXFP8 SwiGLU Gate & Up Projections
kernel void mxfp8_swiglu_gate_up(
    device const uchar* gateWeightBuffer [[buffer(0)]],
    device const uchar* upWeightBuffer [[buffer(1)]],
    device const float* inputVector [[buffer(2)]],
    device float* intermediateState [[buffer(3)]],
    device const uchar* gateScaleBuffer [[buffer(4)]],
    device const uchar* upScaleBuffer [[buffer(5)]],
    constant uint64_t& gateWeightOffset [[buffer(6)]],
    constant uint64_t& gateScaleOffset [[buffer(7)]],
    constant uint64_t& upWeightOffset [[buffer(8)]],
    constant uint64_t& upScaleOffset [[buffer(9)]],
    constant uint32_t& inDim [[buffer(10)]],
    constant uint32_t& intermediateDim [[buffer(11)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= intermediateDim) return;

    uint32_t blocksPerRow = inDim / 32;
    uint64_t gRowStart = gateWeightOffset + ((uint64_t)d * inDim);
    uint64_t gScaleStart = gateScaleOffset + ((uint64_t)d * blocksPerRow);
    uint64_t uRowStart = upWeightOffset + ((uint64_t)d * inDim);
    uint64_t uScaleStart = upScaleOffset + ((uint64_t)d * blocksPerRow);

    float gate_dot = 0.0f;
    float up_dot = 0.0f;

    for (uint32_t b = 0; b < blocksPerRow; b++) {
        uint8_t gScaleByte = gateScaleBuffer[gScaleStart + b];
        float gScale = exp2((float)((int)gScaleByte - 127));

        uint8_t uScaleByte = upScaleBuffer[uScaleStart + b];
        float uScale = exp2((float)((int)uScaleByte - 127));

        uint64_t gBlk = gRowStart + ((uint64_t)b * 32);
        uint64_t uBlk = uRowStart + ((uint64_t)b * 32);
        uint32_t inStart = b * 32;

        for (uint32_t i = 0; i < 32; i++) {
            float inVal = inputVector[inStart + i];
            gate_dot += (unpack_e4m3(gateWeightBuffer[gBlk + i]) * gScale) * inVal;
            up_dot += (unpack_e4m3(upWeightBuffer[uBlk + i]) * uScale) * inVal;
        }
    }

    float silu_gate = gate_dot / (1.0f + exp(-gate_dot));
    intermediateState[d] = silu_gate * up_dot;
}

/// MSL Kernel: Fused MXFP8 Down Projection Accumulator
kernel void mxfp8_down_proj_accumulate(
    device const uchar* downWeightBuffer [[buffer(0)]],
    device const float* intermediateState [[buffer(1)]],
    device float* outputAccumulator [[buffer(2)]],
    device const uchar* downScaleBuffer [[buffer(3)]],
    constant uint64_t& downWeightOffset [[buffer(4)]],
    constant uint64_t& downScaleOffset [[buffer(5)]],
    constant uint32_t& intermediateDim [[buffer(6)]],
    constant uint32_t& inDim [[buffer(7)]],
    constant float& routingWeight [[buffer(8)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= inDim) return;

    uint32_t blocksPerRow = intermediateDim / 32;
    uint64_t dRowStart = downWeightOffset + ((uint64_t)d * intermediateDim);
    uint64_t dScaleStart = downScaleOffset + ((uint64_t)d * blocksPerRow);

    float down_dot = 0.0f;

    for (uint32_t b = 0; b < blocksPerRow; b++) {
        uint8_t dScaleByte = downScaleBuffer[dScaleStart + b];
        float dScale = exp2((float)((int)dScaleByte - 127));

        uint64_t dBlk = dRowStart + ((uint64_t)b * 32);
        uint32_t interStart = b * 32;

        for (uint32_t i = 0; i < 32; i++) {
            down_dot += (unpack_e4m3(downWeightBuffer[dBlk + i]) * dScale) * intermediateState[interStart + i];
        }
    }

    outputAccumulator[d] += routingWeight * down_dot;
}

/// MSL Kernel: General BF16 Matrix-Vector GEMV (out = W * x)
/// Supports 2D batched grid (outDim, batchSize, 1)
kernel void bf16_gemv(
    device const ushort* rawWeightBuffer [[buffer(0)]],
    device const float* inputVector [[buffer(1)]],
    device float* outputVector [[buffer(2)]],
    constant uint64_t& weightOffset [[buffer(3)]],
    constant uint32_t& inDim [[buffer(4)]],
    constant uint32_t& outDim [[buffer(5)]],
    // A block-diagonal projection reads ONE group's columns out of a row wider than
    // the group and writes one group's rows into a vector wider than the group, so a
    // caller batching several positions binds the row strides. Zero means the row is
    // exactly the dimension, which is what every other caller wants.
    constant uint32_t& inputRowStride [[buffer(6)]],
    constant uint32_t& outputRowStride [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint row = pos.x;
    uint tokenIdx = pos.y;
    if (row >= outDim) return;

    uint32_t inStride = inputRowStride != 0u ? inputRowStride : inDim;
    uint32_t outStride = outputRowStride != 0u ? outputRowStride : outDim;
    uint64_t rowWeightStart = (weightOffset / 2) + ((uint64_t)row * inDim);
    device const ushort* wRow = rawWeightBuffer + rowWeightStart;
    device const float* inPtr = inputVector + ((uint64_t)tokenIdx * inStride);

    float dot0 = 0.0f;
    float dot1 = 0.0f;
    uint32_t num4 = inDim / 4;
    for (uint32_t i = 0; i < num4; i++) {
        uint32_t base = i * 4;
        ushort4 w4 = load_ushort4_unaligned(wRow + base);
        float4 in4 = *(device const float4*)(inPtr + base);
        dot0 += (bf16_to_fp32(w4.x) * in4.x) + (bf16_to_fp32(w4.y) * in4.y);
        dot1 += (bf16_to_fp32(w4.z) * in4.z) + (bf16_to_fp32(w4.w) * in4.w);
    }
    // The columns past the last whole four. Every published row of this model is
    // 2,304 or 3,072 wide, so this loop does not run in production -- but a kernel
    // that silently drops `inDim % 4` columns for a shape its signature accepts is
    // a wrong number rather than an error, and
    // `testTheTwoProjectionFormsComputeTheSameDotProduct` is what caught it.
    for (uint32_t i = num4 * 4; i < inDim; i++) {
        dot0 += bf16_to_fp32(wRow[i]) * inPtr[i];
    }

    outputVector[((uint64_t)tokenIdx * outStride) + row] = dot0 + dot1;
}

/// MSL Kernel: BF16 GEMV with the reduction spread across a threadgroup.
///
/// `bf16_gemv` gives one thread a whole output row, so the reduction is a serial
/// loop and the grid is only `outDim * rows` threads tall. That is fine where the
/// row count is large — `attn.wq_b` is 73,728 rows and reaches a few hundred GB/s —
/// and it starves the machine where the row count is small and the reduction is
/// wide: `attn.wo_a` splits into eight groups of 128 rows over 8,192 columns, so a
/// block of eight positions is 1,024 threads in total (`Benchmarks/PERF_FINDINGS.md`,
/// "DSV4.1 #10"). Striding the reduction across lanes also makes a lane's load
/// adjacent to its neighbours' instead of 16 KB away, which is what the one-thread
/// form pays for a scattered warp.
///
/// Grid: (outDim * rows, 1, 1) flat, `row = groupIdx % outDim` and the token is
/// `groupIdx / outDim`. Strides match `bf16_gemv`: zero means the row is exactly
/// the dimension, so a caller batching rows out of a wider layout binds them.
/// `[[threadgroup(0)]]` needs one float per 32 lanes.
kernel void bf16_gemv_rows(
    device const ushort* rawWeightBuffer [[buffer(0)]],
    device const float* inputVector [[buffer(1)]],
    device float* outputVector [[buffer(2)]],
    constant uint64_t& weightOffset [[buffer(3)]],
    constant uint32_t& inDim [[buffer(4)]],
    constant uint32_t& outDim [[buffer(5)]],
    constant uint32_t& inputRowStride [[buffer(6)]],
    constant uint32_t& outputRowStride [[buffer(7)]],
    threadgroup float* partials [[threadgroup(0)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (inDim == 0u || outDim == 0u) return;

    uint32_t row = groupIdx % outDim;
    uint32_t tokenIdx = groupIdx / outDim;
    uint32_t inStride = inputRowStride != 0u ? inputRowStride : inDim;
    uint32_t outStride = outputRowStride != 0u ? outputRowStride : outDim;
    device const ushort* wRow = rawWeightBuffer + (weightOffset / 2) + ((uint64_t)row * inDim);
    device const float* inPtr = inputVector + ((uint64_t)tokenIdx * inStride);

    float dot0 = 0.0f;
    float dot1 = 0.0f;
    uint32_t num4 = inDim / 4;
    for (uint32_t i = lane; i < num4; i += laneCount) {
        uint32_t base = i * 4;
        ushort4 w4 = load_ushort4_unaligned(wRow + base);
        float4 in4 = *(device const float4*)(inPtr + base);
        dot0 += (bf16_to_fp32(w4.x) * in4.x) + (bf16_to_fp32(w4.y) * in4.y);
        dot1 += (bf16_to_fp32(w4.z) * in4.z) + (bf16_to_fp32(w4.w) * in4.w);
    }
    for (uint32_t i = num4 * 4 + lane; i < inDim; i += laneCount) {
        dot0 += bf16_to_fp32(wRow[i]) * inPtr[i];
    }

    // Two accumulators above already buy the loop some independence; what is left
    // is one number per row, so the lanes reduce it in the width of the group.
    float warpTotal = simd_sum(dot0 + dot1);
    if (laneInSimd == 0u) partials[simdIdx] = warpTotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        float total = 0.0f;
        for (uint32_t group = 0; group < simdCount; ++group) {
            total += partials[group];
        }
        outputVector[((uint64_t)tokenIdx * outStride) + row] = total;
    }
}

/// MSL Kernel: BF16 GEMV for a full block of eight positions, reusing every
/// loaded weight value across them.
///
/// `bf16_gemv_rows` gives a threadgroup one (row, token) pair, so a block of eight
/// positions loads the same weight row eight times — 134 MB of loads for a band whose
/// weight is 16.8 MB — and the stage settles at the request rate rather than the
/// memory bandwidth (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #12"). Here a threadgroup
/// owns one output row and streams it ONCE, keeping one accumulator per position, so
/// the weight is read exactly as often as it changes.
///
/// Eight is `DeepSeekV41DevicePlan.chunkSlots`' ceiling, and the accumulators are
/// named rather than indexed because an array indexed by a runtime bound does not stay
/// in registers. A block shorter than eight positions uses `bf16_gemv_rows`.
///
/// Grid: (outDim, 1, 1), one threadgroup per output row. `[[threadgroup(0)]]` needs
/// eight floats per 32 lanes, laid out warp-major.
kernel void bf16_gemv_rows8(
    device const ushort* rawWeightBuffer [[buffer(0)]],
    device const float* inputVector [[buffer(1)]],
    device float* outputVector [[buffer(2)]],
    constant uint64_t& weightOffset [[buffer(3)]],
    constant uint32_t& inDim [[buffer(4)]],
    constant uint32_t& outDim [[buffer(5)]],
    constant uint32_t& inputRowStride [[buffer(6)]],
    constant uint32_t& outputRowStride [[buffer(7)]],
    threadgroup float* partials [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (inDim == 0u || outDim == 0u || row >= outDim) return;

    uint32_t inStride = inputRowStride != 0u ? inputRowStride : inDim;
    uint32_t outStride = outputRowStride != 0u ? outputRowStride : outDim;
    device const ushort* wRow = rawWeightBuffer + (weightOffset / 2) + ((uint64_t)row * inDim);
    // The lane offset comes in through `i`, which starts at `lane`; adding it here as
    // well would shift every load by one lane and still produce plausible numbers.
    device const float* inPtr = inputVector;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float acc4 = 0.0f;
    float acc5 = 0.0f;
    float acc6 = 0.0f;
    float acc7 = 0.0f;
    uint32_t num4 = inDim / 4;
    for (uint32_t i = lane; i < num4; i += laneCount) {
        uint32_t base = i * 4;
        ushort4 w4 = load_ushort4_unaligned(wRow + base);
        float w0 = bf16_to_fp32(w4.x);
        float w1 = bf16_to_fp32(w4.y);
        float w2 = bf16_to_fp32(w4.z);
        float w3 = bf16_to_fp32(w4.w);
        device const float* p = inPtr + base;
        float4 a0 = *(device const float4*)(p);
        float4 a1 = *(device const float4*)(p + inStride);
        float4 a2 = *(device const float4*)(p + 2 * inStride);
        float4 a3 = *(device const float4*)(p + 3 * inStride);
        float4 a4 = *(device const float4*)(p + 4 * inStride);
        float4 a5 = *(device const float4*)(p + 5 * inStride);
        float4 a6 = *(device const float4*)(p + 6 * inStride);
        float4 a7 = *(device const float4*)(p + 7 * inStride);
        acc0 += w0 * a0.x + w1 * a0.y + w2 * a0.z + w3 * a0.w;
        acc1 += w0 * a1.x + w1 * a1.y + w2 * a1.z + w3 * a1.w;
        acc2 += w0 * a2.x + w1 * a2.y + w2 * a2.z + w3 * a2.w;
        acc3 += w0 * a3.x + w1 * a3.y + w2 * a3.z + w3 * a3.w;
        acc4 += w0 * a4.x + w1 * a4.y + w2 * a4.z + w3 * a4.w;
        acc5 += w0 * a5.x + w1 * a5.y + w2 * a5.z + w3 * a5.w;
        acc6 += w0 * a6.x + w1 * a6.y + w2 * a6.z + w3 * a6.w;
        acc7 += w0 * a7.x + w1 * a7.y + w2 * a7.z + w3 * a7.w;
    }
    // The columns past the last whole four, split across the lanes the same way.
    // No published row of this model needs it (2,304 and 3,072 are both multiples
    // of four), but `inDim % 4 != 0` is a shape the signature accepts and dropping
    // those columns is a wrong number, not an error -- `bf16_gemv` had the same
    // omission and `testTheTwoProjectionFormsComputeTheSameDotProduct` caught both.
    for (uint32_t i = num4 * 4 + lane; i < inDim; i += laneCount) {
        float w = bf16_to_fp32(wRow[i]);
        acc0 += w * inPtr[i];
        acc1 += w * *(inPtr + inStride + i);
        acc2 += w * *(inPtr + 2 * inStride + i);
        acc3 += w * *(inPtr + 3 * inStride + i);
        acc4 += w * *(inPtr + 4 * inStride + i);
        acc5 += w * *(inPtr + 5 * inStride + i);
        acc6 += w * *(inPtr + 6 * inStride + i);
        acc7 += w * *(inPtr + 7 * inStride + i);
    }

    // One warp sum per position, then a lane-0 pass over the partials. The layout is
    // warp-major so a warp's eight writes are contiguous.
    float sum0 = simd_sum(acc0);
    float sum1 = simd_sum(acc1);
    float sum2 = simd_sum(acc2);
    float sum3 = simd_sum(acc3);
    float sum4 = simd_sum(acc4);
    float sum5 = simd_sum(acc5);
    float sum6 = simd_sum(acc6);
    float sum7 = simd_sum(acc7);
    if (laneInSimd == 0u) {
        uint32_t base = simdIdx * 8u;
        partials[base + 0u] = sum0;
        partials[base + 1u] = sum1;
        partials[base + 2u] = sum2;
        partials[base + 3u] = sum3;
        partials[base + 4u] = sum4;
        partials[base + 5u] = sum5;
        partials[base + 6u] = sum6;
        partials[base + 7u] = sum7;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        float total0 = 0.0f;
        float total1 = 0.0f;
        float total2 = 0.0f;
        float total3 = 0.0f;
        float total4 = 0.0f;
        float total5 = 0.0f;
        float total6 = 0.0f;
        float total7 = 0.0f;
        for (uint32_t group = 0; group < simdCount; ++group) {
            uint32_t base = group * 8u;
            total0 += partials[base + 0u];
            total1 += partials[base + 1u];
            total2 += partials[base + 2u];
            total3 += partials[base + 3u];
            total4 += partials[base + 4u];
            total5 += partials[base + 5u];
            total6 += partials[base + 6u];
            total7 += partials[base + 7u];
        }
        uint64_t blockOut = row;
        outputVector[blockOut + 0 * outStride] = total0;
        outputVector[blockOut + 1 * outStride] = total1;
        outputVector[blockOut + 2 * outStride] = total2;
        outputVector[blockOut + 3 * outStride] = total3;
        outputVector[blockOut + 4 * outStride] = total4;
        outputVector[blockOut + 5 * outStride] = total5;
        outputVector[blockOut + 6 * outStride] = total6;
        outputVector[blockOut + 7 * outStride] = total7;
    }
}


/// MSL Kernel: `bf16_gemv_rows8` over TWO output rows per threadgroup.
///
/// The block-width A/B (`testWhatAWiderBlockSavesOnAWeightRead`) showed that
/// widening a block from eight positions to sixteen makes these projections WORSE
/// per position — 0.97x, 0.63x, 0.55x — which rules out the weight read as the
/// binding cost, because a wider block reads the same weight bytes for twice the
/// positions. What doubles instead is the INPUT: a threadgroup reading one output
/// row loads every position's vector for the length of that row, so the block's
/// `2 * heads`-wide activations are re-read once per output row, and there are tens
/// of thousands of rows.
///
/// This form shares one input load between two output rows. Same weight bytes, same
/// block width, same total arithmetic; half the input traffic and sixteen
/// accumulators instead of eight. If the input re-read is what the stage pays for,
/// this halves it; if it changes nothing, the input was never the limit and the
/// remaining cost is issue rate.
kernel void bf16_gemv_rows8x2(
    device const ushort* rawWeightBuffer [[buffer(0)]],
    device const float* inputVector [[buffer(1)]],
    device float* outputVector [[buffer(2)]],
    constant uint64_t& weightOffset [[buffer(3)]],
    constant uint32_t& inDim [[buffer(4)]],
    constant uint32_t& outDim [[buffer(5)]],
    constant uint32_t& inputRowStride [[buffer(6)]],
    constant uint32_t& outputRowStride [[buffer(7)]],
    threadgroup float* partials [[threadgroup(0)]],
    uint tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (inDim == 0u || outDim == 0u) return;

    uint32_t inStride = inputRowStride != 0u ? inputRowStride : inDim;
    uint32_t outStride = outputRowStride != 0u ? outputRowStride : outDim;
    uint32_t row0 = tile * 2u;
    if (row0 >= outDim) return;
    uint32_t row1 = row0 + 1u;
    bool hasSecond = row1 < outDim;

    device const ushort* wBase =
        rawWeightBuffer + (weightOffset / 2) + ((uint64_t)row0 * inDim);
    device const float* inPtr = inputVector;

    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a04 = 0.0f, a05 = 0.0f, a06 = 0.0f, a07 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a14 = 0.0f, a15 = 0.0f, a16 = 0.0f, a17 = 0.0f;
    uint32_t num4 = inDim / 4;
    for (uint32_t i = lane; i < num4; i += laneCount) {
        uint32_t base = i * 4;
        // The input load is shared by both rows: that is the whole point of the form.
        device const float* p = inPtr + base;
        float4 i0 = *(device const float4*)(p);
        float4 i1 = *(device const float4*)(p + inStride);
        float4 i2 = *(device const float4*)(p + 2 * inStride);
        float4 i3 = *(device const float4*)(p + 3 * inStride);
        float4 i4 = *(device const float4*)(p + 4 * inStride);
        float4 i5 = *(device const float4*)(p + 5 * inStride);
        float4 i6 = *(device const float4*)(p + 6 * inStride);
        float4 i7 = *(device const float4*)(p + 7 * inStride);

        ushort4 w0 = load_ushort4_unaligned(wBase + base);
        float x0 = bf16_to_fp32(w0.x);
        float x1 = bf16_to_fp32(w0.y);
        float x2 = bf16_to_fp32(w0.z);
        float x3 = bf16_to_fp32(w0.w);
        a00 += x0 * i0.x + x1 * i0.y + x2 * i0.z + x3 * i0.w;
        a01 += x0 * i1.x + x1 * i1.y + x2 * i1.z + x3 * i1.w;
        a02 += x0 * i2.x + x1 * i2.y + x2 * i2.z + x3 * i2.w;
        a03 += x0 * i3.x + x1 * i3.y + x2 * i3.z + x3 * i3.w;
        a04 += x0 * i4.x + x1 * i4.y + x2 * i4.z + x3 * i4.w;
        a05 += x0 * i5.x + x1 * i5.y + x2 * i5.z + x3 * i5.w;
        a06 += x0 * i6.x + x1 * i6.y + x2 * i6.z + x3 * i6.w;
        a07 += x0 * i7.x + x1 * i7.y + x2 * i7.z + x3 * i7.w;

        if (!hasSecond) continue;
        ushort4 w1 = load_ushort4_unaligned(wBase + inDim + base);
        float y0 = bf16_to_fp32(w1.x);
        float y1 = bf16_to_fp32(w1.y);
        float y2 = bf16_to_fp32(w1.z);
        float y3 = bf16_to_fp32(w1.w);
        a10 += y0 * i0.x + y1 * i0.y + y2 * i0.z + y3 * i0.w;
        a11 += y0 * i1.x + y1 * i1.y + y2 * i1.z + y3 * i1.w;
        a12 += y0 * i2.x + y1 * i2.y + y2 * i2.z + y3 * i2.w;
        a13 += y0 * i3.x + y1 * i3.y + y2 * i3.z + y3 * i3.w;
        a14 += y0 * i4.x + y1 * i4.y + y2 * i4.z + y3 * i4.w;
        a15 += y0 * i5.x + y1 * i5.y + y2 * i5.z + y3 * i5.w;
        a16 += y0 * i6.x + y1 * i6.y + y2 * i6.z + y3 * i6.w;
        a17 += y0 * i7.x + y1 * i7.y + y2 * i7.z + y3 * i7.w;
    }

    // Row-major over (row, position), so a warp's writes stay contiguous.
    float acc[16] = {
        a00, a01, a02, a03, a04, a05, a06, a07,
        a10, a11, a12, a13, a14, a15, a16, a17
    };
    float sums[16];
    for (uint32_t index = 0; index < 16u; ++index) {
        sums[index] = simd_sum(acc[index]);
    }
    if (laneInSimd == 0u) {
        uint32_t base = simdIdx * 16u;
        for (uint32_t index = 0; index < 16u; ++index) {
            partials[base + index] = sums[index];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        float total[16];
        for (uint32_t index = 0; index < 16u; ++index) {
            float sum = 0.0f;
            for (uint32_t group = 0; group < simdCount; ++group) {
                sum += partials[group * 16u + index];
            }
            total[index] = sum;
        }
        for (uint32_t position = 0; position < 8u; ++position) {
            outputVector[row0 + position * outStride] = total[position];
        }
        if (hasSecond) {
            for (uint32_t position = 0; position < 8u; ++position) {
                outputVector[row1 + position * outStride] = total[8u + position];
            }
        }
    }
}


/// MSL Kernel: Per-Head RMSNorm for Attention Heads (32-Thread SIMDgroup Cooperative, 2D Grid Aware)
kernel void per_head_rmsnorm_bf16(
    device float* qkVector [[buffer(0)]],
    device const uchar* gammaBuffer [[buffer(1)]],
    constant uint64_t& gammaOffset [[buffer(2)]],
    constant uint32_t& numHeads [[buffer(3)]],
    constant uint32_t& headDim [[buffer(4)]],
    constant uint32_t& headStride [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint headIdx = tgPos.x;
    uint tokenIdx = tgPos.y;
    if (headIdx >= numHeads) return;

    uint64_t offset = (uint64_t)tokenIdx * ((uint64_t)numHeads * headStride) + ((uint64_t)headIdx * headStride);
    uint32_t headDimVec4 = headDim / 4;
    device float4* headVec4 = (device float4*)(qkVector + offset);
    float localSum = 0.0f;

    for (uint32_t d = laneId; d < headDimVec4; d += 32) {
        float4 v = headVec4[d];
        localSum += dot(v, v);
    }
    for (uint32_t d = headDimVec4 * 4 + laneId; d < headDim; d += 32) {
        float v = qkVector[offset + d];
        localSum += v * v;
    }

    float sumSq = simd_sum(localSum);
    float invRms = rsqrt((sumSq / (float)headDim) + eps);

    for (uint32_t d = laneId; d < headDimVec4; d += 32) {
        float4 v = headVec4[d];
        uint64_t byteOff = gammaOffset + ((uint64_t)d * 4 * 2);
        float g0 = read_bf16_unaligned(gammaBuffer + byteOff + 0);
        float g1 = read_bf16_unaligned(gammaBuffer + byteOff + 2);
        float g2 = read_bf16_unaligned(gammaBuffer + byteOff + 4);
        float g3 = read_bf16_unaligned(gammaBuffer + byteOff + 6);
        float4 gamma = float4(g0, g1, g2, g3);
        headVec4[d] = v * invRms * gamma;
    }
    for (uint32_t d = headDimVec4 * 4 + laneId; d < headDim; d += 32) {
        float gamma = read_bf16_unaligned(gammaBuffer + gammaOffset + ((uint64_t)d * 2));
        qkVector[offset + d] = qkVector[offset + d] * invRms * gamma;
    }
}

/// MSL Kernel: Per-Head RMSNorm with F16 Scale Factors (32-Thread SIMDgroup Cooperative, 2D Grid Aware)
kernel void per_head_rmsnorm_f16(
    device float* qkVector [[buffer(0)]],
    device const uchar* gammaBuffer [[buffer(1)]],
    constant uint64_t& gammaOffset [[buffer(2)]],
    constant uint32_t& numHeads [[buffer(3)]],
    constant uint32_t& headDim [[buffer(4)]],
    constant uint32_t& headStride [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint headIdx = tgPos.x;
    uint tokenIdx = tgPos.y;
    if (headIdx >= numHeads) return;

    uint64_t offset = (uint64_t)tokenIdx * ((uint64_t)numHeads * headStride) + ((uint64_t)headIdx * headStride);
    uint32_t headDimVec4 = headDim / 4;
    device float4* headVec4 = (device float4*)(qkVector + offset);
    float localSum = 0.0f;

    for (uint32_t d = laneId; d < headDimVec4; d += 32) {
        float4 v = headVec4[d];
        localSum += dot(v, v);
    }
    for (uint32_t d = headDimVec4 * 4 + laneId; d < headDim; d += 32) {
        float v = qkVector[offset + d];
        localSum += v * v;
    }

    float sumSq = simd_sum(localSum);
    float invRms = rsqrt((sumSq / (float)headDim) + eps);

    for (uint32_t d = laneId; d < headDimVec4; d += 32) {
        float4 v = headVec4[d];
        uint64_t byteOff = gammaOffset + ((uint64_t)d * 4 * 2);
        float g0 = read_f16_unaligned(gammaBuffer + byteOff + 0);
        float g1 = read_f16_unaligned(gammaBuffer + byteOff + 2);
        float g2 = read_f16_unaligned(gammaBuffer + byteOff + 4);
        float g3 = read_f16_unaligned(gammaBuffer + byteOff + 6);
        float4 gamma = float4(g0, g1, g2, g3);
        headVec4[d] = v * invRms * gamma;
    }
    for (uint32_t d = headDimVec4 * 4 + laneId; d < headDim; d += 32) {
        float gamma = read_f16_unaligned(gammaBuffer + gammaOffset + ((uint64_t)d * 2));
        qkVector[offset + d] = qkVector[offset + d] * invRms * gamma;
    }
}

/// MSL Kernel: Per-Head RMSNorm with Offset (1.0 + gamma) for Attention Heads (32-Thread SIMDgroup Cooperative, 2D Grid Aware)
kernel void per_head_rmsnorm_offset_bf16(
    device float* qkVector [[buffer(0)]],
    device const uchar* gammaBuffer [[buffer(1)]],
    constant uint64_t& gammaOffset [[buffer(2)]],
    constant uint32_t& numHeads [[buffer(3)]],
    constant uint32_t& headDim [[buffer(4)]],
    constant uint32_t& headStride [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint headIdx = tgPos.x;
    uint tokenIdx = tgPos.y;
    if (headIdx >= numHeads) return;

    uint64_t offset = (uint64_t)tokenIdx * ((uint64_t)numHeads * headStride) + ((uint64_t)headIdx * headStride);
    uint32_t headDimVec4 = headDim / 4;
    device float4* headVec4 = (device float4*)(qkVector + offset);
    float localSum = 0.0f;

    for (uint32_t d = laneId; d < headDimVec4; d += 32) {
        float4 v = headVec4[d];
        localSum += dot(v, v);
    }
    for (uint32_t d = headDimVec4 * 4 + laneId; d < headDim; d += 32) {
        float v = qkVector[offset + d];
        localSum += v * v;
    }

    float sumSq = simd_sum(localSum);
    float invRms = rsqrt((sumSq / (float)headDim) + eps);

    for (uint32_t d = laneId; d < headDimVec4; d += 32) {
        float4 v = headVec4[d];
        uint64_t byteOff = gammaOffset + ((uint64_t)d * 4 * 2);
        float g0 = read_bf16_unaligned(gammaBuffer + byteOff + 0);
        float g1 = read_bf16_unaligned(gammaBuffer + byteOff + 2);
        float g2 = read_bf16_unaligned(gammaBuffer + byteOff + 4);
        float g3 = read_bf16_unaligned(gammaBuffer + byteOff + 6);
        float4 gamma = float4(g0, g1, g2, g3);
        headVec4[d] = v * invRms * (1.0f + gamma);
    }
    for (uint32_t d = headDimVec4 * 4 + laneId; d < headDim; d += 32) {
        float gamma = read_bf16_unaligned(gammaBuffer + gammaOffset + ((uint64_t)d * 2));
        qkVector[offset + d] = qkVector[offset + d] * invRms * (1.0f + gamma);
    }
}

/// MSL Kernel: Per-Head RMSNorm with F16 Scale Factors (1.0 + gamma offset, 32-Thread SIMDgroup Cooperative, 2D Grid Aware)
kernel void per_head_rmsnorm_offset_f16(
    device float* qkVector [[buffer(0)]],
    device const uchar* gammaBuffer [[buffer(1)]],
    constant uint64_t& gammaOffset [[buffer(2)]],
    constant uint32_t& numHeads [[buffer(3)]],
    constant uint32_t& headDim [[buffer(4)]],
    constant uint32_t& headStride [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint headIdx = tgPos.x;
    uint tokenIdx = tgPos.y;
    if (headIdx >= numHeads) return;

    uint64_t offset = (uint64_t)tokenIdx * ((uint64_t)numHeads * headStride) + ((uint64_t)headIdx * headStride);
    uint32_t headDimVec4 = headDim / 4;
    device float4* headVec4 = (device float4*)(qkVector + offset);
    float localSum = 0.0f;

    for (uint32_t d = laneId; d < headDimVec4; d += 32) {
        float4 v = headVec4[d];
        localSum += dot(v, v);
    }
    for (uint32_t d = headDimVec4 * 4 + laneId; d < headDim; d += 32) {
        float v = qkVector[offset + d];
        localSum += v * v;
    }

    float sumSq = simd_sum(localSum);
    float invRms = rsqrt((sumSq / (float)headDim) + eps);

    for (uint32_t d = laneId; d < headDimVec4; d += 32) {
        float4 v = headVec4[d];
        uint64_t byteOff = gammaOffset + ((uint64_t)d * 4 * 2);
        float g0 = read_f16_unaligned(gammaBuffer + byteOff + 0);
        float g1 = read_f16_unaligned(gammaBuffer + byteOff + 2);
        float g2 = read_f16_unaligned(gammaBuffer + byteOff + 4);
        float g3 = read_f16_unaligned(gammaBuffer + byteOff + 6);
        float4 gamma = float4(g0, g1, g2, g3);
        headVec4[d] = v * invRms * (1.0f + gamma);
    }
    for (uint32_t d = headDimVec4 * 4 + laneId; d < headDim; d += 32) {
        float gamma = read_f16_unaligned(gammaBuffer + gammaOffset + ((uint64_t)d * 2));
        qkVector[offset + d] = qkVector[offset + d] * invRms * (1.0f + gamma);
    }
}

/// MSL Kernel: Fused Rotary Position Embeddings (RoPE) for Qwen 3.5 / Ornith 1.5 with custom stride (2D Grid Aware)
kernel void apply_rope_qwen(
    device float* qkVector [[buffer(0)]],
    constant uint32_t& tokenPos [[buffer(1)]],
    constant uint32_t& numHeads [[buffer(2)]],
    constant uint32_t& headDim [[buffer(3)]],
    constant uint32_t& rotaryDim [[buffer(4)]],
    constant uint32_t& headStride [[buffer(5)]],
    constant float& ropeTheta [[buffer(6)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint headIdx = pos.x;
    uint tokenIdx = pos.y;
    if (headIdx >= numHeads) return;

    uint32_t effectivePos = tokenPos + tokenIdx;
    uint64_t headBase = (uint64_t)tokenIdx * ((uint64_t)numHeads * headStride) + ((uint64_t)headIdx * headStride);
    uint32_t halfRotary = rotaryDim / 2;

    for (uint32_t i = 0; i < halfRotary; i++) {
        float exponent = (2.0f * (float)i) / (float)rotaryDim;
        float freq = 1.0f / pow(ropeTheta, exponent);
        float angle = (float)effectivePos * freq;
        float cosVal = cos(angle);
        float sinVal = sin(angle);

        uint64_t idx0 = headBase + i;
        uint64_t idx1 = headBase + i + halfRotary;

        float v0 = qkVector[idx0];
        float v1 = qkVector[idx1];

        qkVector[idx0] = v0 * cosVal - v1 * sinVal;
        qkVector[idx1] = v0 * sinVal + v1 * cosVal;
    }
}

/// MSL Kernel: Proportional RoPE (Gemma 4 global layers). Unlike the standard
/// kernel, the rotation pairs element `i` with `i + headDim/2` and the frequency
/// denominator is the full `headDim` (not the reduced rotary dimension); only the
/// first `rotaryDim/2` angle pairs rotate, the rest are left untouched (p-RoPE).
kernel void apply_rope_proportional(
    device float* qkVector [[buffer(0)]],
    constant uint32_t& tokenPos [[buffer(1)]],
    constant uint32_t& numHeads [[buffer(2)]],
    constant uint32_t& headDim [[buffer(3)]],
    constant uint32_t& rotaryDim [[buffer(4)]],
    constant uint32_t& headStride [[buffer(5)]],
    constant float& ropeTheta [[buffer(6)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint headIdx = pos.x;
    uint tokenIdx = pos.y;
    if (headIdx >= numHeads) return;

    uint32_t effectivePos = tokenPos + tokenIdx;
    uint64_t headBase = (uint64_t)tokenIdx * ((uint64_t)numHeads * headStride) + ((uint64_t)headIdx * headStride);
    uint32_t halfHead = headDim / 2;
    uint32_t active = rotaryDim / 2;

    for (uint32_t i = 0; i < active; i++) {
        float exponent = (2.0f * (float)i) / (float)headDim;
        float freq = 1.0f / pow(ropeTheta, exponent);
        float angle = (float)effectivePos * freq;
        float cosVal = cos(angle);
        float sinVal = sin(angle);

        uint64_t idx0 = headBase + i;
        uint64_t idx1 = headBase + i + halfHead;

        float v0 = qkVector[idx0];
        float v1 = qkVector[idx1];

        qkVector[idx0] = v0 * cosVal - v1 * sinVal;
        qkVector[idx1] = v0 * sinVal + v1 * cosVal;
    }
}

/// MSL Kernel: Fused Interleaved Rotary Position Embeddings (RoPE) for Ling-3.0-tiny / MLA (2D Grid Aware)
kernel void apply_rope_interleaved(
    device float* qkVector [[buffer(0)]],
    constant uint32_t& tokenPos [[buffer(1)]],
    constant uint32_t& numHeads [[buffer(2)]],
    constant uint32_t& headDim [[buffer(3)]],
    constant uint32_t& rotaryDim [[buffer(4)]],
    constant uint32_t& headStride [[buffer(5)]],
    constant float& ropeTheta [[buffer(6)]],
    constant uint32_t& ropeOffset [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint headIdx = pos.x;
    uint tokenIdx = pos.y;
    if (headIdx >= numHeads) return;

    uint32_t effectivePos = tokenPos + tokenIdx;
    uint64_t headBase = (uint64_t)tokenIdx * ((uint64_t)numHeads * headStride) + ((uint64_t)headIdx * headStride) + (uint64_t)ropeOffset;
    uint32_t halfRotary = rotaryDim / 2;

    float tempRot[64];
    for (uint32_t i = 0; i < halfRotary && i < 32; i++) {
        float exponent = (2.0f * (float)i) / (float)rotaryDim;
        float freq = 1.0f / pow(ropeTheta, exponent);
        float angle = (float)effectivePos * freq;
        float cosVal = cos(angle);
        float sinVal = sin(angle);

        float v0 = qkVector[headBase + (i * 2)];
        float v1 = qkVector[headBase + (i * 2 + 1)];

        tempRot[i] = v0 * cosVal - v1 * sinVal;
        tempRot[halfRotary + i] = v0 * sinVal + v1 * cosVal;
    }

    for (uint32_t d = 0; d < rotaryDim && d < 64; d++) {
        qkVector[headBase + d] = tempRot[d];
    }
}

/// MSL Kernel: Stores current K and V vectors into the Layer's KV-Cache (2D Grid Aware)
kernel void store_kv_cache(
    device const float* kVector [[buffer(0)]],
    device const float* vVector [[buffer(1)]],
    device float* kCacheBuffer [[buffer(2)]],
    device float* vCacheBuffer [[buffer(3)]],
    constant uint32_t& tokenPos [[buffer(4)]],
    constant uint32_t& numKvHeads [[buffer(5)]],
    constant uint32_t& headDim [[buffer(6)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint elemIdx = pos.x;
    uint tokenIdx = pos.y;
    uint32_t kvStride = numKvHeads * headDim;
    if (elemIdx >= kvStride) return;

    uint32_t effectivePos = tokenPos + tokenIdx;
    uint32_t inOffset = (tokenIdx * kvStride) + elemIdx;
    uint32_t cacheOffset = (effectivePos * kvStride) + elemIdx;
    kCacheBuffer[cacheOffset] = kVector[inOffset];
    vCacheBuffer[cacheOffset] = vVector[inOffset];
}

/// MSL Kernel: Stores current K and V vectors into the Layer's KV-Cache in FP16 (Half Precision, 2D Grid Aware)
kernel void store_kv_cache_f16(
    device const float* kVector [[buffer(0)]],
    device const float* vVector [[buffer(1)]],
    device half* kCacheBuffer [[buffer(2)]],
    device half* vCacheBuffer [[buffer(3)]],
    constant uint32_t& tokenPos [[buffer(4)]],
    constant uint32_t& numKvHeads [[buffer(5)]],
    constant uint32_t& headDim [[buffer(6)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint elemIdx = pos.x;
    uint tokenIdx = pos.y;
    uint32_t kvStride = numKvHeads * headDim;
    if (elemIdx >= kvStride) return;

    uint32_t effectivePos = tokenPos + tokenIdx;
    uint32_t inOffset = (tokenIdx * kvStride) + elemIdx;
    uint32_t cacheOffset = (effectivePos * kvStride) + elemIdx;
    kCacheBuffer[cacheOffset] = half(kVector[inOffset]);
    vCacheBuffer[cacheOffset] = half(vVector[inOffset]);
}

/// MSL Kernel: Dynamically quantizes current K and V vectors to INT8 with per-head scaling factors (2D Grid Aware)
kernel void store_kv_cache_fp8(
    device const float* kVector [[buffer(0)]],
    device const float* vVector [[buffer(1)]],
    device char* kCacheBuffer [[buffer(2)]],
    device char* vCacheBuffer [[buffer(3)]],
    device half* kScaleBuffer [[buffer(4)]],
    device half* vScaleBuffer [[buffer(5)]],
    constant uint32_t& tokenPos [[buffer(6)]],
    constant uint32_t& numKvHeads [[buffer(7)]],
    constant uint32_t& headDim [[buffer(8)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint kvHeadIdx = tgPos.x;
    uint tokenIdx = tgPos.y;
    uint laneId = tid.x;
    if (kvHeadIdx >= numKvHeads) return;

    uint32_t effectivePos = tokenPos + tokenIdx;
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t inVectorBase = (uint32_t)tokenIdx * kvStride + kvHeadIdx * headDim;
    uint32_t cacheHeadBase = (effectivePos * kvStride) + kvHeadIdx * headDim;
    uint32_t scaleIdx = effectivePos * numKvHeads + kvHeadIdx;

    float local_max_k = 0.0f;
    float local_max_v = 0.0f;

    for (uint32_t d = laneId; d < headDim; d += 32) {
        local_max_k = max(local_max_k, abs(kVector[inVectorBase + d]));
        local_max_v = max(local_max_v, abs(vVector[inVectorBase + d]));
    }

    float head_max_k = simd_max(local_max_k);
    float head_max_v = simd_max(local_max_v);

    float scale_k = max(head_max_k, 1e-7f) / 127.0f;
    float scale_v = max(head_max_v, 1e-7f) / 127.0f;
    float inv_scale_k = 1.0f / scale_k;
    float inv_scale_v = 1.0f / scale_v;

    if (laneId == 0) {
        kScaleBuffer[scaleIdx] = half(scale_k);
        vScaleBuffer[scaleIdx] = half(scale_v);
    }

    for (uint32_t d = laneId; d < headDim; d += 32) {
        float qk = clamp(round(kVector[inVectorBase + d] * inv_scale_k), -127.0f, 127.0f);
        float qv = clamp(round(vVector[inVectorBase + d] * inv_scale_v), -127.0f, 127.0f);
        kCacheBuffer[cacheHeadBase + d] = char(qk);
        vCacheBuffer[cacheHeadBase + d] = char(qv);
    }
}

///// MSL Kernel: Grouped-Query Attention (GQA) Autoregressive Decoding with Online Softmax & Sigmoid Output Gating (FP32, 2D Grid Aware)
kernel void gqa_attention_decode_fused(
    device const float* qGateVector [[buffer(0)]], // [8192] = 16 heads * (Q[256] + Gate[256])
    device const float* kCacheBuffer [[buffer(1)]],
    device const float* vCacheBuffer [[buffer(2)]],
    device float* attnOutBuffer [[buffer(3)]],     // [4096] = 16 heads * 256
    constant uint32_t& seqLen [[buffer(4)]],
    constant uint32_t& numQHeads [[buffer(5)]],
    constant uint32_t& numKvHeads [[buffer(6)]],
    constant uint32_t& headDim [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint qHeadIdx = pos.x;
    uint tokenIdx = pos.y;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;

    uint32_t qStride = headDim * 2;
    uint32_t qHeadBase = (tokenIdx * numQHeads * qStride) + (qHeadIdx * qStride);
    uint32_t gateBase = qHeadBase + headDim;
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    float invSqrtHeadDim = rsqrt((float)headDim);

    // Online Softmax Accumulator (FlashAttention style, 1 pass, 0 stack arrays)
    float acc[256];
    for (uint32_t d = 0; d < headDim; d++) {
        acc[d] = 0.0f;
    }

    float m = -1e20f; // running max score
    float l = 0.0f;   // running sum of exponents

    uint32_t currentSeqLen = (seqLen == 0) ? (tokenIdx + 1) : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + tokenIdx + 1) : seqLen);

    for (uint32_t tau = 0; tau < currentSeqLen; tau++) {
        uint32_t kBase = (tau * kvStride) + kvHeadBase;
        float dot = 0.0f;
        for (uint32_t d = 0; d < headDim; d++) {
            dot += qGateVector[qHeadBase + d] * kCacheBuffer[kBase + d];
        }
        float score = dot * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (tau * kvStride) + kvHeadBase;
        for (uint32_t d = 0; d < headDim; d++) {
            acc[d] = (acc[d] * alpha) + (beta * vCacheBuffer[vBase + d]);
        }
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint32_t outOffset = (tokenIdx * numQHeads * headDim) + (qHeadIdx * headDim);

    for (uint32_t d = 0; d < headDim; d++) {
        float ctx = acc[d] * invL;
        float g = qGateVector[gateBase + d];
        float sig_g = 1.0f / (1.0f + exp(-g));
        attnOutBuffer[outOffset + d] = ctx * sig_g;
    }
}

/// MSL Kernel: Grouped-Query Attention (GQA) Autoregressive Decoding with Online Softmax & Sigmoid Output Gating (FP16 KV-Cache, 2D Grid Aware)
kernel void gqa_attention_decode_fused_f16(
    device const float* qGateVector [[buffer(0)]], // [8192] = 16 heads * (Q[256] + Gate[256])
    device const half* kCacheBuffer [[buffer(1)]],
    device const half* vCacheBuffer [[buffer(2)]],
    device float* attnOutBuffer [[buffer(3)]],     // [4096] = 16 heads * 256
    constant uint32_t& seqLen [[buffer(4)]],
    constant uint32_t& numQHeads [[buffer(5)]],
    constant uint32_t& numKvHeads [[buffer(6)]],
    constant uint32_t& headDim [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint qHeadIdx = pos.x;
    uint tokenIdx = pos.y;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;

    uint32_t qStride = headDim * 2;
    uint32_t qHeadBase = (tokenIdx * numQHeads * qStride) + (qHeadIdx * qStride);
    uint32_t gateBase = qHeadBase + headDim;
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    float invSqrtHeadDim = rsqrt((float)headDim);

    float4 acc[64];
    uint32_t headDimVec = headDim / 4;
    for (uint32_t d = 0; d < headDimVec; d++) {
        acc[d] = float4(0.0f);
    }

    float m = -1e20f; // running max score
    float l = 0.0f;   // running sum of exponents

    device const float4* qHeadVec = (device const float4*)(qGateVector + qHeadBase);
    uint32_t currentSeqLen = (seqLen == 0) ? (tokenIdx + 1) : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + tokenIdx + 1) : seqLen);

    for (uint32_t tau = 0; tau < currentSeqLen; tau++) {
        uint32_t kBase = (tau * kvStride) + kvHeadBase;
        device const half4* kVec = (device const half4*)(kCacheBuffer + kBase);
        
        float dot_val = 0.0f;
        for (uint32_t d = 0; d < headDimVec; d++) {
            dot_val += dot(qHeadVec[d], float4(kVec[d]));
        }
        float score = dot_val * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (tau * kvStride) + kvHeadBase;
        device const half4* vVec = (device const half4*)(vCacheBuffer + vBase);
        for (uint32_t d = 0; d < headDimVec; d++) {
            acc[d] = (acc[d] * alpha) + (beta * float4(vVec[d]));
        }
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint32_t outOffset = (tokenIdx * numQHeads * headDim) + (qHeadIdx * headDim);

    for (uint32_t d = 0; d < headDim; d++) {
        uint32_t vecIdx = d / 4;
        uint32_t compIdx = d % 4;
        float ctx = acc[vecIdx][compIdx] * invL;
        float g = qGateVector[gateBase + d];
        float sig_g = 1.0f / (1.0f + exp(-g));
        attnOutBuffer[outOffset + d] = ctx * sig_g;
    }
}

/// MSL Kernel: Grouped-Query Attention (GQA) Autoregressive Decoding with Online Softmax & Sigmoid Output Gating (FP8 Quantized KV-Cache, 2D Grid Aware)
kernel void gqa_attention_decode_fused_fp8(
    device const float* qGateVector [[buffer(0)]], // [8192] = 16 heads * (Q[256] + Gate[256])
    device const char* kCacheBuffer [[buffer(1)]],
    device const char* vCacheBuffer [[buffer(2)]],
    device const half* kScaleBuffer [[buffer(3)]],
    device const half* vScaleBuffer [[buffer(4)]],
    device float* attnOutBuffer [[buffer(5)]],     // [4096] = 16 heads * 256
    constant uint32_t& seqLen [[buffer(6)]],
    constant uint32_t& numQHeads [[buffer(7)]],
    constant uint32_t& numKvHeads [[buffer(8)]],
    constant uint32_t& headDim [[buffer(9)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint qHeadIdx = pos.x;
    uint tokenIdx = pos.y;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;

    uint32_t qStride = headDim * 2;
    uint32_t qHeadBase = (tokenIdx * numQHeads * qStride) + (qHeadIdx * qStride);
    uint32_t gateBase = qHeadBase + headDim;
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    float invSqrtHeadDim = rsqrt((float)headDim);

    float4 acc[64];
    uint32_t headDimVec = headDim / 4;
    for (uint32_t d = 0; d < headDimVec; d++) {
        acc[d] = float4(0.0f);
    }

    float m = -1e20f;
    float l = 0.0f;

    device const float4* qHeadVec = (device const float4*)(qGateVector + qHeadBase);
    uint32_t currentSeqLen = (seqLen == 0) ? (tokenIdx + 1) : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + tokenIdx + 1) : seqLen);

    for (uint32_t tau = 0; tau < currentSeqLen; tau++) {
        uint32_t scaleIdx = (tau * numKvHeads) + kvHeadIdx;
        float kScale = float(kScaleBuffer[scaleIdx]);
        float vScale = float(vScaleBuffer[scaleIdx]);

        uint32_t kBase = (tau * kvStride) + kvHeadBase;
        device const char4* kVec4 = (device const char4*)(kCacheBuffer + kBase);

        float dot_raw = 0.0f;
        for (uint32_t d = 0; d < headDimVec; d++) {
            char4 k = kVec4[d];
            float4 kVec = float4(float(k.x), float(k.y), float(k.z), float(k.w));
            dot_raw += dot(qHeadVec[d], kVec);
        }
        float score = (dot_raw * kScale) * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (tau * kvStride) + kvHeadBase;
        device const char4* vVec4 = (device const char4*)(vCacheBuffer + vBase);
        float beta_vScale = beta * vScale;
        for (uint32_t d = 0; d < headDimVec; d++) {
            char4 v = vVec4[d];
            float4 vVec = float4(float(v.x), float(v.y), float(v.z), float(v.w));
            acc[d] = (acc[d] * alpha) + (beta_vScale * vVec);
        }
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint32_t outOffset = (tokenIdx * numQHeads * headDim) + (qHeadIdx * headDim);

    for (uint32_t d = 0; d < headDim; d++) {
        uint32_t vecIdx = d / 4;
        uint32_t compIdx = d % 4;
        float ctx = acc[vecIdx][compIdx] * invL;
        float g = qGateVector[gateBase + d];
        float sig_g = 1.0f / (1.0f + exp(-g));
        attnOutBuffer[outOffset + d] = ctx * sig_g;
    }
}

/// MSL Kernel: Standard Grouped-Query Attention (GQA) Autoregressive Decoding for LLaMA / Mistral / Nanbeige (FP32, 2D Grid Aware)
kernel void gqa_attention_decode_standard(
    device const float* qVector [[buffer(0)]],     // [numQHeads * headDim]
    device const float* kCacheBuffer [[buffer(1)]],
    device const float* vCacheBuffer [[buffer(2)]],
    device float* attnOutBuffer [[buffer(3)]],     // [numQHeads * headDim]
    constant uint32_t& seqLen [[buffer(4)]],
    constant uint32_t& numQHeads [[buffer(5)]],
    constant uint32_t& numKvHeads [[buffer(6)]],
    constant uint32_t& headDim [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint qHeadIdx = pos.x;
    uint tokenIdx = pos.y;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;

    uint32_t qHeadBase = (tokenIdx * numQHeads * headDim) + (qHeadIdx * headDim);
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    float invSqrtHeadDim = rsqrt((float)headDim);

    // Online Softmax Accumulator (float4 vectorized)
    float4 acc[64];
    uint32_t headDimVec = headDim / 4;
    for (uint32_t d = 0; d < headDimVec; d++) {
        acc[d] = float4(0.0f);
    }

    float m = -1e20f; // running max score
    float l = 0.0f;   // running sum of exponents

    device const float4* qHeadVec = (device const float4*)(qVector + qHeadBase);
    uint32_t currentSeqLen = (seqLen == 0) ? (tokenIdx + 1) : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + tokenIdx + 1) : seqLen);

    for (uint32_t tau = 0; tau < currentSeqLen; tau++) {
        uint32_t kBase = (tau * kvStride) + kvHeadBase;
        device const float4* kVec = (device const float4*)(kCacheBuffer + kBase);
        
        float dot_val = 0.0f;
        for (uint32_t d = 0; d < headDimVec; d++) {
            dot_val += dot(qHeadVec[d], kVec[d]);
        }
        float score = dot_val * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (tau * kvStride) + kvHeadBase;
        device const float4* vVec = (device const float4*)(vCacheBuffer + vBase);
        for (uint32_t d = 0; d < headDimVec; d++) {
            acc[d] = (acc[d] * alpha) + (beta * vVec[d]);
        }
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint32_t outOffset = (tokenIdx * numQHeads * headDim) + (qHeadIdx * headDim);
    device float4* outVec = (device float4*)(attnOutBuffer + outOffset);

    for (uint32_t d = 0; d < headDimVec; d++) {
        outVec[d] = acc[d] * invL;
    }
}

/// MSL Kernel: Standard Grouped-Query Attention (GQA) Autoregressive Decoding for LLaMA / Mistral / Nanbeige (FP16 KV-Cache, 2D Grid Aware)
kernel void gqa_attention_decode_standard_f16(
    device const float* qVector [[buffer(0)]],     // [numQHeads * headDim]
    device const half* kCacheBuffer [[buffer(1)]],
    device const half* vCacheBuffer [[buffer(2)]],
    device float* attnOutBuffer [[buffer(3)]],     // [numQHeads * headDim]
    constant uint32_t& seqLen [[buffer(4)]],
    constant uint32_t& numQHeads [[buffer(5)]],
    constant uint32_t& numKvHeads [[buffer(6)]],
    constant uint32_t& headDim [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint qHeadIdx = pos.x;
    uint tokenIdx = pos.y;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;

    uint32_t qHeadBase = (tokenIdx * numQHeads * headDim) + (qHeadIdx * headDim);
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    float invSqrtHeadDim = rsqrt((float)headDim);

    // Online Softmax Accumulator (float4 vectorized)
    float4 acc[64];
    uint32_t headDimVec = headDim / 4;
    for (uint32_t d = 0; d < headDimVec; d++) {
        acc[d] = float4(0.0f);
    }

    float m = -1e20f; // running max score
    float l = 0.0f;   // running sum of exponents

    device const float4* qHeadVec = (device const float4*)(qVector + qHeadBase);
    uint32_t currentSeqLen = (seqLen == 0) ? (tokenIdx + 1) : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + tokenIdx + 1) : seqLen);

    for (uint32_t tau = 0; tau < currentSeqLen; tau++) {
        uint32_t kBase = (tau * kvStride) + kvHeadBase;
        device const half4* kVec = (device const half4*)(kCacheBuffer + kBase);
        
        float dot_val = 0.0f;
        for (uint32_t d = 0; d < headDimVec; d++) {
            dot_val += dot(qHeadVec[d], float4(kVec[d]));
        }
        float score = dot_val * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (tau * kvStride) + kvHeadBase;
        device const half4* vVec = (device const half4*)(vCacheBuffer + vBase);
        for (uint32_t d = 0; d < headDimVec; d++) {
            acc[d] = (acc[d] * alpha) + (beta * float4(vVec[d]));
        }
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint32_t outOffset = (tokenIdx * numQHeads * headDim) + (qHeadIdx * headDim);
    device float4* outVec = (device float4*)(attnOutBuffer + outOffset);

    for (uint32_t d = 0; d < headDimVec; d++) {
        outVec[d] = acc[d] * invL;
    }
}

/// MSL Kernel: Standard Grouped-Query Attention (GQA) Autoregressive Decoding for LLaMA / Mistral / Nanbeige (FP8 Quantized KV-Cache, 2D Grid Aware)
kernel void gqa_attention_decode_standard_fp8(
    device const float* qVector [[buffer(0)]],     // [numQHeads * headDim]
    device const char* kCacheBuffer [[buffer(1)]],
    device const char* vCacheBuffer [[buffer(2)]],
    device const half* kScaleBuffer [[buffer(3)]],
    device const half* vScaleBuffer [[buffer(4)]],
    device float* attnOutBuffer [[buffer(5)]],     // [numQHeads * headDim]
    constant uint32_t& seqLen [[buffer(6)]],
    constant uint32_t& numQHeads [[buffer(7)]],
    constant uint32_t& numKvHeads [[buffer(8)]],
    constant uint32_t& headDim [[buffer(9)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint qHeadIdx = pos.x;
    uint tokenIdx = pos.y;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;

    uint32_t qHeadBase = (tokenIdx * numQHeads * headDim) + (qHeadIdx * headDim);
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    float invSqrtHeadDim = rsqrt((float)headDim);

    float4 acc[64];
    uint32_t headDimVec = headDim / 4;
    for (uint32_t d = 0; d < headDimVec; d++) {
        acc[d] = float4(0.0f);
    }

    float m = -1e20f;
    float l = 0.0f;

    device const float4* qHeadVec = (device const float4*)(qVector + qHeadBase);
    uint32_t currentSeqLen = (seqLen == 0) ? (tokenIdx + 1) : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + tokenIdx + 1) : seqLen);

    for (uint32_t tau = 0; tau < currentSeqLen; tau++) {
        uint32_t scaleIdx = (tau * numKvHeads) + kvHeadIdx;
        float kScale = float(kScaleBuffer[scaleIdx]);
        float vScale = float(vScaleBuffer[scaleIdx]);

        uint32_t kBase = (tau * kvStride) + kvHeadBase;
        device const char4* kVec4 = (device const char4*)(kCacheBuffer + kBase);

        float dot_raw = 0.0f;
        for (uint32_t d = 0; d < headDimVec; d++) {
            char4 k = kVec4[d];
            float4 kVec = float4(float(k.x), float(k.y), float(k.z), float(k.w));
            dot_raw += dot(qHeadVec[d], kVec);
        }
        float score = (dot_raw * kScale) * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (tau * kvStride) + kvHeadBase;
        device const char4* vVec4 = (device const char4*)(vCacheBuffer + vBase);
        float beta_vScale = beta * vScale;
        for (uint32_t d = 0; d < headDimVec; d++) {
            char4 v = vVec4[d];
            float4 vVec = float4(float(v.x), float(v.y), float(v.z), float(v.w));
            acc[d] = (acc[d] * alpha) + (beta_vScale * vVec);
        }
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint32_t outOffset = (tokenIdx * numQHeads * headDim) + (qHeadIdx * headDim);
    device float4* outVec = (device float4*)(attnOutBuffer + outOffset);

    for (uint32_t d = 0; d < headDimVec; d++) {
        outVec[d] = acc[d] * invL;
    }
}

/// MSL Kernel: GQA Autoregressive Decoding with Headwise Sigmoid Output Gate (Spark 2.5) + Optional Sliding Window (FP8 Quantized KV-Cache, 2D Grid Aware)
kernel void gqa_attention_decode_headgate_fp8(
    device const float* qVector [[buffer(0)]],     // [numQHeads * headDim]
    device const char* kCacheBuffer [[buffer(1)]],
    device const char* vCacheBuffer [[buffer(2)]],
    device const half* kScaleBuffer [[buffer(3)]],
    device const half* vScaleBuffer [[buffer(4)]],
    device float* attnOutBuffer [[buffer(5)]],     // [numQHeads * headDim]
    device const float* gateVector [[buffer(6)]],  // [numQHeads] per-head gate logits
    constant uint32_t& seqLen [[buffer(7)]],
    constant uint32_t& numQHeads [[buffer(8)]],
    constant uint32_t& numKvHeads [[buffer(9)]],
    constant uint32_t& headDim [[buffer(10)]],
    constant uint32_t& slidingWindow [[buffer(11)]], // 0 = full attention
    uint2 pos [[thread_position_in_grid]]
) {
    uint qHeadIdx = pos.x;
    uint tokenIdx = pos.y;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;

    uint32_t qHeadBase = (tokenIdx * numQHeads * headDim) + (qHeadIdx * headDim);
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    float invSqrtHeadDim = rsqrt((float)headDim);

    float4 acc[64];
    uint32_t headDimVec = headDim / 4;
    for (uint32_t d = 0; d < headDimVec; d++) {
        acc[d] = float4(0.0f);
    }

    float m = -1e20f;
    float l = 0.0f;

    device const float4* qHeadVec = (device const float4*)(qVector + qHeadBase);
    uint32_t currentSeqLen = (seqLen == 0) ? (tokenIdx + 1) : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + tokenIdx + 1) : seqLen);
    uint32_t windowStart = (slidingWindow > 0 && currentSeqLen > slidingWindow) ? (currentSeqLen - slidingWindow) : 0;

    for (uint32_t tau = windowStart; tau < currentSeqLen; tau++) {
        uint32_t scaleIdx = (tau * numKvHeads) + kvHeadIdx;
        float kScale = float(kScaleBuffer[scaleIdx]);
        float vScale = float(vScaleBuffer[scaleIdx]);

        uint32_t kBase = (tau * kvStride) + kvHeadBase;
        device const char4* kVec4 = (device const char4*)(kCacheBuffer + kBase);

        float dot_raw = 0.0f;
        for (uint32_t d = 0; d < headDimVec; d++) {
            char4 k = kVec4[d];
            float4 kVec = float4(float(k.x), float(k.y), float(k.z), float(k.w));
            dot_raw += dot(qHeadVec[d], kVec);
        }
        float score = (dot_raw * kScale) * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (tau * kvStride) + kvHeadBase;
        device const char4* vVec4 = (device const char4*)(vCacheBuffer + vBase);
        float beta_vScale = beta * vScale;
        for (uint32_t d = 0; d < headDimVec; d++) {
            char4 v = vVec4[d];
            float4 vVec = float4(float(v.x), float(v.y), float(v.z), float(v.w));
            acc[d] = (acc[d] * alpha) + (beta_vScale * vVec);
        }
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float gateLogit = gateVector[(tokenIdx * numQHeads) + qHeadIdx];
    float sigGate = 1.0f / (1.0f + exp(-gateLogit));
    uint32_t outOffset = (tokenIdx * numQHeads * headDim) + (qHeadIdx * headDim);
    device float4* outVec = (device float4*)(attnOutBuffer + outOffset);

    for (uint32_t d = 0; d < headDimVec; d++) {
        outVec[d] = acc[d] * invL * sigGate;
    }
}

/// MSL Kernel: Chunked GQA Autoregressive Decoding with Headwise Sigmoid Output Gate
/// (FP8 Quantized KV-Cache). Flash-decoding split-K: grid (numQHeads, numChunks); each
/// thread runs an online-softmax partial over its KV chunk (dequantizing INT8 elements
/// with per-head scales) and writes (m, l, acc) partials. The precision-agnostic
/// gqa_attention_decode_headgate_f16_chunked_combine merges partials and applies the gate.
kernel void gqa_attention_decode_headgate_fp8_chunked(
    device const float* qVector [[buffer(0)]],
    device const char* kCacheBuffer [[buffer(1)]],
    device const char* vCacheBuffer [[buffer(2)]],
    device const half* kScaleBuffer [[buffer(3)]],
    device const half* vScaleBuffer [[buffer(4)]],
    device float* partialM [[buffer(5)]],     // [numQHeads * numChunks]
    device float* partialL [[buffer(6)]],     // [numQHeads * numChunks]
    device float* partialAcc [[buffer(7)]],   // [numQHeads * numChunks * headDim]
    constant uint32_t& seqLen [[buffer(8)]],
    constant uint32_t& numQHeads [[buffer(9)]],
    constant uint32_t& numKvHeads [[buffer(10)]],
    constant uint32_t& headDim [[buffer(11)]],
    constant uint32_t& slidingWindow [[buffer(12)]],
    constant uint32_t& chunkSize [[buffer(13)]],
    uint2 pos [[thread_position_in_grid]],
    uint2 gridDim [[threadgroups_per_grid]]
) {
    uint qHeadIdx = pos.x;
    uint chunkIdx = pos.y;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;

    uint32_t qHeadBase = (qHeadIdx * headDim);
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    float invSqrtHeadDim = rsqrt((float)headDim);

    float4 acc[64];
    uint32_t headDimVec = headDim / 4;
    for (uint32_t d = 0; d < headDimVec; d++) {
        acc[d] = float4(0.0f);
    }

    float m = -1e20f;
    float l = 0.0f;

    device const float4* qHeadVec = (device const float4*)(qVector + qHeadBase);
    uint32_t currentSeqLen = (seqLen == 0) ? 1 : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + 1) : seqLen);
    uint32_t windowStart = (slidingWindow > 0 && currentSeqLen > slidingWindow) ? (currentSeqLen - slidingWindow) : 0;

    uint32_t chunkStart = windowStart + chunkIdx * chunkSize;
    uint32_t chunkEnd = min(chunkStart + chunkSize, currentSeqLen);

    for (uint32_t tau = chunkStart; tau < chunkEnd; tau++) {
        uint32_t scaleIdx = (tau * numKvHeads) + kvHeadIdx;
        float kScale = float(kScaleBuffer[scaleIdx]);
        float vScale = float(vScaleBuffer[scaleIdx]);

        uint32_t kBase = (tau * kvStride) + kvHeadBase;
        device const char4* kVec4 = (device const char4*)(kCacheBuffer + kBase);

        float dot_raw = 0.0f;
        for (uint32_t d = 0; d < headDimVec; d++) {
            char4 k = kVec4[d];
            float4 kVec = float4(float(k.x), float(k.y), float(k.z), float(k.w));
            dot_raw += dot(qHeadVec[d], kVec);
        }
        float score = (dot_raw * kScale) * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (tau * kvStride) + kvHeadBase;
        device const char4* vVec4 = (device const char4*)(vCacheBuffer + vBase);
        float beta_vScale = beta * vScale;
        for (uint32_t d = 0; d < headDimVec; d++) {
            char4 v = vVec4[d];
            float4 vVec = float4(float(v.x), float(v.y), float(v.z), float(v.w));
            acc[d] = (acc[d] * alpha) + (beta_vScale * vVec);
        }
    }

    uint32_t partIdx = (qHeadIdx * gridDim.y) + chunkIdx;
    partialM[partIdx] = m;
    partialL[partIdx] = l;
    device float4* accOut = (device float4*)(partialAcc + (((uint64_t)partIdx * headDim)));
    for (uint32_t d = 0; d < headDimVec; d++) {
        accOut[d] = acc[d];
    }
}

/// MSL Kernel: Chunked GQA decode with FUSED Q+Gate vector (FP8 Quantized KV-Cache).
/// Flash-decoding split-K variant of gqa_attention_decode_fused_fp8: grid (numQHeads,
/// numChunks); each thread computes an online-softmax partial over its KV chunk
/// (dequantizing INT8 elements with per-head scales) and writes (m, l, acc) partials.
/// The precision-agnostic gqa_attention_decode_fused_f16_chunked_combine merges the
/// partials and applies the elementwise sigmoid gate from the fused Q+Gate layout.
kernel void gqa_attention_decode_fused_fp8_chunked(
    device const float* qGateVector [[buffer(0)]], // [numQHeads * (headDim*2)] = Q|Gate per head
    device const char* kCacheBuffer [[buffer(1)]],
    device const char* vCacheBuffer [[buffer(2)]],
    device const half* kScaleBuffer [[buffer(3)]],
    device const half* vScaleBuffer [[buffer(4)]],
    device float* partialM [[buffer(5)]],
    device float* partialL [[buffer(6)]],
    device float* partialAcc [[buffer(7)]],
    constant uint32_t& seqLen [[buffer(8)]],
    constant uint32_t& numQHeads [[buffer(9)]],
    constant uint32_t& numKvHeads [[buffer(10)]],
    constant uint32_t& headDim [[buffer(11)]],
    constant uint32_t& chunkSize [[buffer(12)]],
    uint2 pos [[thread_position_in_grid]],
    uint2 gridDim [[threadgroups_per_grid]]
) {
    uint qHeadIdx = pos.x;
    uint chunkIdx = pos.y;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;

    uint32_t qStride = headDim * 2;
    uint32_t qHeadBase = (qHeadIdx * qStride);
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    float invSqrtHeadDim = rsqrt((float)headDim);

    float4 acc[64];
    uint32_t headDimVec = headDim / 4;
    for (uint32_t d = 0; d < headDimVec; d++) {
        acc[d] = float4(0.0f);
    }

    float m = -1e20f;
    float l = 0.0f;

    device const float4* qHeadVec = (device const float4*)(qGateVector + qHeadBase);
    uint32_t currentSeqLen = (seqLen == 0) ? 1 : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + 1) : seqLen);

    uint32_t chunkStart = chunkIdx * chunkSize;
    uint32_t chunkEnd = min(chunkStart + chunkSize, currentSeqLen);

    for (uint32_t tau = chunkStart; tau < chunkEnd; tau++) {
        uint32_t scaleIdx = (tau * numKvHeads) + kvHeadIdx;
        float kScale = float(kScaleBuffer[scaleIdx]);
        float vScale = float(vScaleBuffer[scaleIdx]);

        uint32_t kBase = (tau * kvStride) + kvHeadBase;
        device const char4* kVec4 = (device const char4*)(kCacheBuffer + kBase);

        float dot_raw = 0.0f;
        for (uint32_t d = 0; d < headDimVec; d++) {
            char4 k = kVec4[d];
            float4 kVec = float4(float(k.x), float(k.y), float(k.z), float(k.w));
            dot_raw += dot(qHeadVec[d], kVec);
        }
        float score = (dot_raw * kScale) * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (tau * kvStride) + kvHeadBase;
        device const char4* vVec4 = (device const char4*)(vCacheBuffer + vBase);
        float beta_vScale = beta * vScale;
        for (uint32_t d = 0; d < headDimVec; d++) {
            char4 v = vVec4[d];
            float4 vVec = float4(float(v.x), float(v.y), float(v.z), float(v.w));
            acc[d] = (acc[d] * alpha) + (beta_vScale * vVec);
        }
    }

    uint32_t partIdx = (qHeadIdx * gridDim.y) + chunkIdx;
    partialM[partIdx] = m;
    partialL[partIdx] = l;
    device float4* accOut = (device float4*)(partialAcc + (((uint64_t)partIdx * headDim)));
    for (uint32_t d = 0; d < headDimVec; d++) {
        accOut[d] = acc[d];
    }
}

/// MSL Kernel: GQA Autoregressive Decoding with Headwise Sigmoid Output Gate (Spark 2.5) + Optional Sliding Window (FP32 KV-Cache, 2D Grid Aware)
kernel void gqa_attention_decode_headgate(
    device const float* qVector [[buffer(0)]],     // [numQHeads * headDim]
    device const float* kCacheBuffer [[buffer(1)]],
    device const float* vCacheBuffer [[buffer(2)]],
    device float* attnOutBuffer [[buffer(3)]],     // [numQHeads * headDim]
    device const float* gateVector [[buffer(4)]],  // [numQHeads] per-head gate logits
    constant uint32_t& seqLen [[buffer(5)]],
    constant uint32_t& numQHeads [[buffer(6)]],
    constant uint32_t& numKvHeads [[buffer(7)]],
    constant uint32_t& headDim [[buffer(8)]],
    constant uint32_t& slidingWindow [[buffer(9)]], // 0 = full attention
    uint2 pos [[thread_position_in_grid]]
) {
    uint qHeadIdx = pos.x;
    uint tokenIdx = pos.y;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;

    uint32_t qHeadBase = (tokenIdx * numQHeads * headDim) + (qHeadIdx * headDim);
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    float invSqrtHeadDim = rsqrt((float)headDim);

    float4 acc[64];
    uint32_t headDimVec = headDim / 4;
    for (uint32_t d = 0; d < headDimVec; d++) {
        acc[d] = float4(0.0f);
    }

    float m = -1e20f;
    float l = 0.0f;

    device const float4* qHeadVec = (device const float4*)(qVector + qHeadBase);
    uint32_t currentSeqLen = (seqLen == 0) ? (tokenIdx + 1) : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + tokenIdx + 1) : seqLen);
    uint32_t windowStart = (slidingWindow > 0 && currentSeqLen > slidingWindow) ? (currentSeqLen - slidingWindow) : 0;

    for (uint32_t tau = windowStart; tau < currentSeqLen; tau++) {
        uint32_t kBase = (tau * kvStride) + kvHeadBase;
        device const float4* kVec = (device const float4*)(kCacheBuffer + kBase);

        float dot_val = 0.0f;
        for (uint32_t d = 0; d < headDimVec; d++) {
            dot_val += dot(qHeadVec[d], kVec[d]);
        }
        float score = dot_val * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (tau * kvStride) + kvHeadBase;
        device const float4* vVec = (device const float4*)(vCacheBuffer + vBase);
        for (uint32_t d = 0; d < headDimVec; d++) {
            acc[d] = (acc[d] * alpha) + (beta * vVec[d]);
        }
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float gateLogit = gateVector[(tokenIdx * numQHeads) + qHeadIdx];
    float sigGate = 1.0f / (1.0f + exp(-gateLogit));
    uint32_t outOffset = (tokenIdx * numQHeads * headDim) + (qHeadIdx * headDim);
    device float4* outVec = (device float4*)(attnOutBuffer + outOffset);

    for (uint32_t d = 0; d < headDimVec; d++) {
        outVec[d] = acc[d] * invL * sigGate;
    }
}

/// MSL Kernel: GQA Autoregressive Decoding with Headwise Sigmoid Output Gate (Spark 2.5) + Optional Sliding Window (FP16 KV-Cache, 2D Grid Aware)
kernel void gqa_attention_decode_headgate_f16(
    device const float* qVector [[buffer(0)]],     // [numQHeads * headDim]
    device const half* kCacheBuffer [[buffer(1)]],
    device const half* vCacheBuffer [[buffer(2)]],
    device float* attnOutBuffer [[buffer(3)]],     // [numQHeads * headDim]
    device const float* gateVector [[buffer(4)]],  // [numQHeads] per-head gate logits
    constant uint32_t& seqLen [[buffer(5)]],
    constant uint32_t& numQHeads [[buffer(6)]],
    constant uint32_t& numKvHeads [[buffer(7)]],
    constant uint32_t& headDim [[buffer(8)]],
    constant uint32_t& slidingWindow [[buffer(9)]], // 0 = full attention
    uint2 pos [[thread_position_in_grid]]
) {
    uint qHeadIdx = pos.x;
    uint tokenIdx = pos.y;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;

    uint32_t qHeadBase = (tokenIdx * numQHeads * headDim) + (qHeadIdx * headDim);
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    float invSqrtHeadDim = rsqrt((float)headDim);

    float4 acc[64];
    uint32_t headDimVec = headDim / 4;
    for (uint32_t d = 0; d < headDimVec; d++) {
        acc[d] = float4(0.0f);
    }

    float m = -1e20f;
    float l = 0.0f;

    device const float4* qHeadVec = (device const float4*)(qVector + qHeadBase);
    uint32_t currentSeqLen = (seqLen == 0) ? (tokenIdx + 1) : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + tokenIdx + 1) : seqLen);
    uint32_t windowStart = (slidingWindow > 0 && currentSeqLen > slidingWindow) ? (currentSeqLen - slidingWindow) : 0;

    for (uint32_t tau = windowStart; tau < currentSeqLen; tau++) {
        uint32_t kBase = (tau * kvStride) + kvHeadBase;
        device const half4* kVec = (device const half4*)(kCacheBuffer + kBase);

        float dot_val = 0.0f;
        for (uint32_t d = 0; d < headDimVec; d++) {
            dot_val += dot(qHeadVec[d], float4(kVec[d]));
        }
        float score = dot_val * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (tau * kvStride) + kvHeadBase;
        device const half4* vVec = (device const half4*)(vCacheBuffer + vBase);
        for (uint32_t d = 0; d < headDimVec; d++) {
            acc[d] = (acc[d] * alpha) + (beta * float4(vVec[d]));
        }
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float gateLogit = gateVector[(tokenIdx * numQHeads) + qHeadIdx];
    float sigGate = 1.0f / (1.0f + exp(-gateLogit));
    uint32_t outOffset = (tokenIdx * numQHeads * headDim) + (qHeadIdx * headDim);
    device float4* outVec = (device float4*)(attnOutBuffer + outOffset);

    for (uint32_t d = 0; d < headDimVec; d++) {
        outVec[d] = acc[d] * invL * sigGate;
    }
}

///// MSL Kernel: Causal 1D Convolution with Shift Register State & SiLU Activation
/// Used in Ornith Gated DeltaNet recurrent layer prefix
kernel void causal_conv1d_silu(
    device const float* inRaw [[buffer(0)]],
    device const uchar* convWeight [[buffer(1)]],
    device float* convState [[buffer(2)]],
    device float* outQKV [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint32_t& numChannels [[buffer(5)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= numChannels) return;

    uint32_t stateBase = c * 4;
    float s0 = convState[stateBase + 1];
    float s1 = convState[stateBase + 2];
    float s2 = convState[stateBase + 3];
    float s3 = inRaw[c];

    convState[stateBase + 0] = s0;
    convState[stateBase + 1] = s1;
    convState[stateBase + 2] = s2;
    convState[stateBase + 3] = s3;

    device const uchar* wBase = convWeight + weightOffset + ((uint64_t)c * 4 * 2);
    float w0 = read_bf16_unaligned(wBase + 0 * 2);
    float w1 = read_bf16_unaligned(wBase + 1 * 2);
    float w2 = read_bf16_unaligned(wBase + 2 * 2);
    float w3 = read_bf16_unaligned(wBase + 3 * 2);

    float convVal = (w0 * s0) + (w1 * s1) + (w2 * s2) + (w3 * s3);
    float siluVal = convVal / (1.0f + exp(-convVal));
    outQKV[c] = siluVal;
}

/// MSL Kernel: Per-head L2 Normalization on Q and K vectors for Linear Attention
kernel void l2_norm_qk(
    device float* qkvVector [[buffer(0)]],
    constant uint32_t& numHeads [[buffer(1)]],
    constant uint32_t& headDim [[buffer(2)]],
    uint headIdx [[thread_position_in_grid]]
) {
    if (headIdx >= numHeads) return;

    // Q head at headIdx * 128
    uint32_t qBase = headIdx * headDim;
    float qSumSq = 0.0f;
    for (uint32_t i = 0; i < headDim; i++) {
        float v = qkvVector[qBase + i];
        qSumSq += v * v;
    }
    float invQNorm = rsqrt(qSumSq + 1e-6f);
    for (uint32_t i = 0; i < headDim; i++) {
        qkvVector[qBase + i] *= invQNorm;
    }

    // K head at (numHeads * headDim) + headIdx * headDim
    uint32_t kBase = (numHeads * headDim) + (headIdx * headDim);
    float kSumSq = 0.0f;
    for (uint32_t i = 0; i < headDim; i++) {
        float v = qkvVector[kBase + i];
        kSumSq += v * v;
    }
    float invKNorm = rsqrt(kSumSq + 1e-6f);
    for (uint32_t i = 0; i < headDim; i++) {
        qkvVector[kBase + i] *= invKNorm;
    }
}

/// MSL Kernel: Gated Recurrent Linear Attention (DeltaNet with 32-Thread SIMDgroup Parallelization & 128-bit Vector Loads)
kernel void linear_attention_recurrent_step(
    device const float* qkvVector [[buffer(0)]], // [8192] = normalized Q[2048] + normalized K[2048] + V[4096]
    device const float* zVector [[buffer(1)]],   // [4096] (Gate)
    device const float* aVector [[buffer(2)]],   // [32]
    device const float* bVector [[buffer(3)]],   // [32]
    device const uchar* aLogBuf [[buffer(4)]],   // [32] (BF16)
    device const uchar* dtBiasBuf [[buffer(5)]], // [32] (BF16)
    device const uchar* normBuf [[buffer(6)]],   // [128] (BF16)
    device float* stateMatrix [[buffer(7)]],     // [32 heads, 128 keyDim, 128 valDim]
    device float* outputVector [[buffer(8)]],    // [4096]
    constant uint64_t& aLogOffset [[buffer(9)]],
    constant uint64_t& dtBiasOffset [[buffer(10)]],
    constant uint64_t& normOffset [[buffer(11)]],
    constant uint32_t& numValHeads [[buffer(12)]],// 32
    constant uint32_t& numKeyHeads [[buffer(13)]],// 16
    constant uint32_t& headDim [[buffer(14)]],   // 128
    constant float& eps [[buffer(15)]],          // 1e-6
    uint headIdx [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    if (headIdx >= numValHeads) return;

    uint32_t keyHeadIdx = headIdx / (numValHeads / numKeyHeads); // headIdx / 2

    // Offsets
    uint32_t qBase = keyHeadIdx * headDim;
    uint32_t kBase = 2048 + (keyHeadIdx * headDim);
    uint32_t vBase = 4096 + (headIdx * headDim);
    uint32_t zBase = headIdx * headDim;
    uint32_t outBase = headIdx * headDim;
    uint32_t stateBase = headIdx * headDim * headDim;

    // Decay rate computation: alpha = exp(-exp(A_log) * softplus(a + dt_bias))
    float aLogVal = read_bf16_unaligned(aLogBuf + aLogOffset + ((uint64_t)headIdx * 2));
    float dtBiasVal = read_bf16_unaligned(dtBiasBuf + dtBiasOffset + ((uint64_t)headIdx * 2));
    float aVal = aVector[headIdx];
    float bVal = bVector[headIdx];

    float x = aVal + dtBiasVal;
    float dt = (x > 20.0f) ? x : ((x < -20.0f) ? exp(x) : log(1.0f + exp(x))); // stable softplus
    float alpha = exp(-exp(aLogVal) * dt);
    float beta = 1.0f / (1.0f + exp(-bVal));     // sigmoid(b)

    uint32_t headDimVec4 = headDim / 4;
    device const float4* kVec4 = (device const float4*)(qkvVector + kBase);
    device const float4* qVec4 = (device const float4*)(qkvVector + qBase);
    float invSqrtHeadDim = rsqrt((float)headDim);

    // Each thread in the 32-thread SIMDgroup handles rows i = laneId, laneId + 32, laneId + 64, laneId + 96
    float y_local[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t row_indices[4];
    uint32_t numLocalRows = 0;
    float localSumSq = 0.0f;

    for (uint32_t i = laneId; i < headDim; i += 32) {
        row_indices[numLocalRows] = i;
        uint32_t sRowBase = stateBase + (i * headDim);
        device float4* sRowVec4 = (device float4*)(stateMatrix + sRowBase);

        // Step 1: Sk_i = sum_j (S[i, j] * k[j]) using 128-bit float4 loads
        float Sk_i = 0.0f;
        for (uint32_t j = 0; j < headDimVec4; j++) {
            Sk_i += dot(sRowVec4[j], kVec4[j]);
        }

        // Step 2 & 3: u_i = v_i - alpha * Sk_i, update state and compute y_i
        float vi = qkvVector[vBase + i];
        float ui = vi - (alpha * Sk_i);
        float betaUi = beta * ui;

        float yi = 0.0f;
        for (uint32_t j = 0; j < headDimVec4; j++) {
            float4 sOld = sRowVec4[j];
            float4 kj = kVec4[j];
            float4 sNew = (alpha * sOld) + (betaUi * kj);
            sRowVec4[j] = sNew;
            yi += dot(sNew, qVec4[j]);
        }
        yi *= invSqrtHeadDim;

        y_local[numLocalRows] = yi;
        localSumSq += yi * yi;
        numLocalRows++;
    }

    // Step 4: Per-head RMSNorm across all 128 rows via 1-cycle SIMD reduction
    float totalSumSq = simd_sum(localSumSq);
    float invRms = rsqrt((totalSumSq / (float)headDim) + eps);

    // Step 5: Normalization, weight scale, and SiLU gating (Gated DeltaNet)
    for (uint32_t r = 0; r < numLocalRows; r++) {
        uint32_t i = row_indices[r];
        float normW = read_bf16_unaligned(normBuf + normOffset + ((uint64_t)i * 2));
        float yNorm = y_local[r] * invRms * normW;

        float z = zVector[zBase + i];
        float silu_z = z / (1.0f + exp(-z));

        outputVector[outBase + i] = yNorm * silu_z;
    }
}

/// MSL Kernel: Gated Recurrent Linear Attention with Sigmoid Output Gating (e.g. Qwen 3.8 Flash Next / qwen4_exp)
kernel void linear_attention_recurrent_step_sigmoid(
    device const float* qkvVector [[buffer(0)]], // [8192] = normalized Q[2048] + normalized K[2048] + V[4096]
    device const float* zVector [[buffer(1)]],   // [4096] (Gate)
    device const float* aVector [[buffer(2)]],   // [32]
    device const float* bVector [[buffer(3)]],   // [32]
    device const uchar* aLogBuf [[buffer(4)]],   // [32] (BF16)
    device const uchar* dtBiasBuf [[buffer(5)]], // [32] (BF16)
    device const uchar* normBuf [[buffer(6)]],   // [128] (BF16)
    device float* stateMatrix [[buffer(7)]],     // [32 heads, 128 keyDim, 128 valDim]
    device float* outputVector [[buffer(8)]],    // [4096]
    constant uint64_t& aLogOffset [[buffer(9)]],
    constant uint64_t& dtBiasOffset [[buffer(10)]],
    constant uint64_t& normOffset [[buffer(11)]],
    constant uint32_t& numValHeads [[buffer(12)]],// 32
    constant uint32_t& numKeyHeads [[buffer(13)]],// 16
    constant uint32_t& headDim [[buffer(14)]],   // 128
    constant float& eps [[buffer(15)]],          // 1e-6
    uint headIdx [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    if (headIdx >= numValHeads) return;

    uint32_t keyHeadIdx = headIdx / (numValHeads / numKeyHeads); // headIdx / 2

    // Offsets
    uint32_t qBase = keyHeadIdx * headDim;
    uint32_t kBase = 2048 + (keyHeadIdx * headDim);
    uint32_t vBase = 4096 + (headIdx * headDim);
    uint32_t zBase = headIdx * headDim;
    uint32_t outBase = headIdx * headDim;
    uint32_t stateBase = headIdx * headDim * headDim;

    // Decay rate computation: alpha = exp(-exp(A_log) * softplus(a + dt_bias))
    float aLogVal = read_bf16_unaligned(aLogBuf + aLogOffset + ((uint64_t)headIdx * 2));
    float dtBiasVal = read_bf16_unaligned(dtBiasBuf + dtBiasOffset + ((uint64_t)headIdx * 2));
    float aVal = aVector[headIdx];
    float bVal = bVector[headIdx];

    float x = aVal + dtBiasVal;
    float dt = (x > 20.0f) ? x : ((x < -20.0f) ? exp(x) : log(1.0f + exp(x))); // stable softplus
    float alpha = exp(-exp(aLogVal) * dt);
    float beta = 1.0f / (1.0f + exp(-bVal));     // sigmoid(b)

    uint32_t headDimVec4 = headDim / 4;
    device const float4* kVec4 = (device const float4*)(qkvVector + kBase);
    device const float4* qVec4 = (device const float4*)(qkvVector + qBase);
    float invSqrtHeadDim = rsqrt((float)headDim);

    // Each thread in the 32-thread SIMDgroup handles rows i = laneId, laneId + 32, laneId + 64, laneId + 96
    float y_local[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t row_indices[4];
    uint32_t numLocalRows = 0;
    float localSumSq = 0.0f;

    for (uint32_t i = laneId; i < headDim; i += 32) {
        row_indices[numLocalRows] = i;
        uint32_t sRowBase = stateBase + (i * headDim);
        device float4* sRowVec4 = (device float4*)(stateMatrix + sRowBase);

        // Step 1: Sk_i = sum_j (S[i, j] * k[j]) using 128-bit float4 loads
        float Sk_i = 0.0f;
        for (uint32_t j = 0; j < headDimVec4; j++) {
            Sk_i += dot(sRowVec4[j], kVec4[j]);
        }

        // Step 2 & 3: u_i = v_i - alpha * Sk_i, update state and compute y_i
        float vi = qkvVector[vBase + i];
        float ui = vi - (alpha * Sk_i);
        float betaUi = beta * ui;

        float yi = 0.0f;
        for (uint32_t j = 0; j < headDimVec4; j++) {
            float4 sOld = sRowVec4[j];
            float4 kj = kVec4[j];
            float4 sNew = (alpha * sOld) + (betaUi * kj);
            sRowVec4[j] = sNew;
            yi += dot(sNew, qVec4[j]);
        }
        yi *= invSqrtHeadDim;

        y_local[numLocalRows] = yi;
        localSumSq += yi * yi;
        numLocalRows++;
    }

    // Step 4: Per-head RMSNorm across all 128 rows via 1-cycle SIMD reduction
    float totalSumSq = simd_sum(localSumSq);
    float invRms = rsqrt((totalSumSq / (float)headDim) + eps);

    // Step 5: Normalization, weight scale, and Sigmoid gating (GDN with Sigmoid Output Gate)
    for (uint32_t r = 0; r < numLocalRows; r++) {
        uint32_t i = row_indices[r];
        float normW = read_bf16_unaligned(normBuf + normOffset + ((uint64_t)i * 2));
        float yNorm = y_local[r] * invRms * normW;

        float z = zVector[zBase + i];
        float sig_z = 1.0f / (1.0f + exp(-z));

        outputVector[outBase + i] = yNorm * sig_z;
    }
}

/// MSL Kernel: Causal 1D Convolution over entire prompt sequence (P tokens) with Shift Register State & SiLU Activation
kernel void causal_conv1d_sequence_silu(
    device const float* inRawSeq [[buffer(0)]],      // [seqLen, numChannels]
    device const uchar* convWeight [[buffer(1)]],     // [numChannels, 4] (BF16)
    device float* convState [[buffer(2)]],           // [numChannels, 4] (shift register)
    device float* outQKVSeq [[buffer(3)]],           // [seqLen, numChannels]
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint32_t& numChannels [[buffer(5)]],
    constant uint32_t& seqLen [[buffer(6)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= numChannels) return;

    uint32_t stateBase = c * 4;
    float s0 = convState[stateBase + 0];
    float s1 = convState[stateBase + 1];
    float s2 = convState[stateBase + 2];
    float s3 = convState[stateBase + 3];

    device const uchar* wBase = convWeight + weightOffset + ((uint64_t)c * 4 * 2);
    float w0 = read_bf16_unaligned(wBase + 0 * 2);
    float w1 = read_bf16_unaligned(wBase + 1 * 2);
    float w2 = read_bf16_unaligned(wBase + 2 * 2);
    float w3 = read_bf16_unaligned(wBase + 3 * 2);

    for (uint32_t p = 0; p < seqLen; p++) {
        float inVal = inRawSeq[((uint64_t)p * numChannels) + c];
        s0 = s1;
        s1 = s2;
        s2 = s3;
        s3 = inVal;

        float convVal = (w0 * s0) + (w1 * s1) + (w2 * s2) + (w3 * s3);
        float siluVal = convVal / (1.0f + exp(-convVal));
        outQKVSeq[((uint64_t)p * numChannels) + c] = siluVal;
    }

    // Persist final state for subsequent autoregressive decoding steps
    convState[stateBase + 0] = s0;
    convState[stateBase + 1] = s1;
    convState[stateBase + 2] = s2;
    convState[stateBase + 3] = s3;
}

/// MSL Kernel: Per-head L2 Normalization on Q and K vectors across all sequence tokens
/// Grid: (numHeads, seqLen, 1)
kernel void l2_norm_qk_sequence(
    device float* qkvVectorSeq [[buffer(0)]], // [seqLen, qkvDim]
    constant uint32_t& numHeads [[buffer(1)]],
    constant uint32_t& headDim [[buffer(2)]],
    constant uint32_t& qkvDim [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint headIdx = pos.x;
    uint p = pos.y;
    if (headIdx >= numHeads) return;

    device float* qkvToken = qkvVectorSeq + ((uint64_t)p * qkvDim);

    // Q head at headIdx * headDim
    uint32_t qBase = headIdx * headDim;
    float qSumSq = 0.0f;
    for (uint32_t i = 0; i < headDim; i++) {
        float v = qkvToken[qBase + i];
        qSumSq += v * v;
    }
    float invQNorm = rsqrt(qSumSq + 1e-6f);
    for (uint32_t i = 0; i < headDim; i++) {
        qkvToken[qBase + i] *= invQNorm;
    }

    // K head at (numHeads * headDim) + (headIdx * headDim)
    uint32_t kBase = (numHeads * headDim) + (headIdx * headDim);
    float kSumSq = 0.0f;
    for (uint32_t i = 0; i < headDim; i++) {
        float v = qkvToken[kBase + i];
        kSumSq += v * v;
    }
    float invKNorm = rsqrt(kSumSq + 1e-6f);
    for (uint32_t i = 0; i < headDim; i++) {
        qkvToken[kBase + i] *= invKNorm;
    }
}

/// MSL Kernel: Gated DeltaNet (GDN) Recurrent Linear Attention over entire sequence (DeltaNet with 32-Thread SIMDgroup Parallelization)
/// Grid: (numValHeads, 1, 1), threadgroup: (32, 1, 1)
kernel void linear_attention_recurrent_sequence(
    device const float* qkvVectorSeq [[buffer(0)]], // [seqLen, qkvStride]
    device const float* zVectorSeq [[buffer(1)]],   // [seqLen, zStride]
    device const float* aVectorSeq [[buffer(2)]],   // [seqLen, aStride]
    device const float* bVectorSeq [[buffer(3)]],   // [seqLen, bStride]
    device const uchar* aLogBuf [[buffer(4)]],      // [numValHeads] (BF16)
    device const uchar* dtBiasBuf [[buffer(5)]],    // [numValHeads] (BF16)
    device const uchar* normBuf [[buffer(6)]],      // [headDim] (BF16)
    device float* stateMatrix [[buffer(7)]],        // [numValHeads, headDim, headDim]
    device float* outputVectorSeq [[buffer(8)]],    // [seqLen, outStride]
    constant uint64_t& aLogOffset [[buffer(9)]],
    constant uint64_t& dtBiasOffset [[buffer(10)]],
    constant uint64_t& normOffset [[buffer(11)]],
    constant uint32_t& numValHeads [[buffer(12)]],  // 48 (or 32)
    constant uint32_t& numKeyHeads [[buffer(13)]],  // 16
    constant uint32_t& headDim [[buffer(14)]],      // 128
    constant float& eps [[buffer(15)]],             // 1e-6
    constant uint32_t& seqLen [[buffer(16)]],
    uint headIdx [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    if (headIdx >= numValHeads) return;

    uint32_t keyHeadIdx = headIdx / (numValHeads / numKeyHeads); // e.g. headIdx / 3 for 48/16
    uint32_t headDimVec4 = headDim / 4;
    float invSqrtHeadDim = rsqrt((float)headDim);

    uint32_t qBaseInToken = keyHeadIdx * headDim;
    uint32_t kBaseInToken = (numKeyHeads * headDim) + (keyHeadIdx * headDim);
    uint32_t vBaseInToken = (2 * numKeyHeads * headDim) + (headIdx * headDim);
    uint32_t zBaseInToken = headIdx * headDim;
    uint32_t outBaseInToken = headIdx * headDim;
    uint32_t stateBase = headIdx * headDim * headDim;

    uint32_t qkvStride = (2 * numKeyHeads + numValHeads) * headDim;
    uint32_t zStride = numValHeads * headDim;
    uint32_t aStride = numValHeads;
    uint32_t bStride = numValHeads;
    uint32_t outStride = numValHeads * headDim;

    float aLogVal = read_bf16_unaligned(aLogBuf + aLogOffset + ((uint64_t)headIdx * 2));
    float dtBiasVal = read_bf16_unaligned(dtBiasBuf + dtBiasOffset + ((uint64_t)headIdx * 2));
    float expALog = exp(aLogVal);

    uint32_t row_indices[4];
    uint32_t numLocalRows = 0;
    for (uint32_t i = laneId; i < headDim; i += 32) {
        row_indices[numLocalRows++] = i;
    }

    for (uint32_t p = 0; p < seqLen; p++) {
        uint64_t qkvTokenBase = (uint64_t)p * qkvStride;
        uint64_t zTokenBase   = (uint64_t)p * zStride;
        uint64_t aTokenBase   = (uint64_t)p * aStride;
        uint64_t bTokenBase   = (uint64_t)p * bStride;
        uint64_t outTokenBase = (uint64_t)p * outStride;

        float aVal = aVectorSeq[aTokenBase + headIdx];
        float bVal = bVectorSeq[bTokenBase + headIdx];

        float x = aVal + dtBiasVal;
        float dt = (x > 20.0f) ? x : ((x < -20.0f) ? exp(x) : log(1.0f + exp(x)));
        float alpha = exp(-expALog * dt);
        float beta = 1.0f / (1.0f + exp(-bVal));

        device const float* qkvToken = qkvVectorSeq + qkvTokenBase;
        device const float4* kVec4 = (device const float4*)(qkvToken + kBaseInToken);
        device const float4* qVec4 = (device const float4*)(qkvToken + qBaseInToken);

        float y_local[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float localSumSq = 0.0f;

        for (uint32_t r = 0; r < numLocalRows; r++) {
            uint32_t i = row_indices[r];
            uint32_t sRowBase = stateBase + (i * headDim);
            device float4* sRowVec4 = (device float4*)(stateMatrix + sRowBase);

            float Sk_i = 0.0f;
            for (uint32_t j = 0; j < headDimVec4; j++) {
                Sk_i += dot(sRowVec4[j], kVec4[j]);
            }
            Sk_i *= alpha;

            float v_val = qkvToken[vBaseInToken + i];
            float delta_v_i = beta * (v_val - Sk_i);

            for (uint32_t j = 0; j < headDimVec4; j++) {
                sRowVec4[j] = (sRowVec4[j] * alpha) + (delta_v_i * kVec4[j]);
            }

            float y_i = 0.0f;
            for (uint32_t j = 0; j < headDimVec4; j++) {
                y_i += dot(sRowVec4[j], qVec4[j]);
            }
            y_i *= invSqrtHeadDim;

            y_local[r] = y_i;
            localSumSq += y_i * y_i;
        }

        float headSumSq = simd_sum(localSumSq);
        float rms = rsqrt((headSumSq / (float)headDim) + eps);

        device const float* zToken = zVectorSeq + zTokenBase;
        device float* outToken = outputVectorSeq + outTokenBase;

        for (uint32_t r = 0; r < numLocalRows; r++) {
            uint32_t i = row_indices[r];
            float gamma = read_bf16_unaligned(normBuf + normOffset + ((uint64_t)i * 2));
            float yNorm = y_local[r] * rms * gamma;

            float z = zToken[zBaseInToken + i];
            float silu_z = z / (1.0f + exp(-z));

            outToken[outBaseInToken + i] = yNorm * silu_z;
        }
    }
}

/// MSL Kernel: Prefill Gated DeltaNet Recurrent Scan across entire prompt sequence (P tokens) with Sigmoid Output Gating
kernel void linear_attention_recurrent_sequence_sigmoid(
    device const float* qkvVectorSeq [[buffer(0)]], // [seqLen, (2*keyHeads + valHeads)*headDim]
    device const float* zVectorSeq [[buffer(1)]],   // [seqLen, valHeads*headDim]
    device const float* aVectorSeq [[buffer(2)]],   // [seqLen, valHeads]
    device const float* bVectorSeq [[buffer(3)]],   // [seqLen, valHeads]
    device const uchar* aLogBuf [[buffer(4)]],      // [valHeads] (BF16)
    device const uchar* dtBiasBuf [[buffer(5)]],    // [valHeads] (BF16)
    device const uchar* normBuf [[buffer(6)]],      // [headDim] (BF16)
    device float* stateMatrix [[buffer(7)]],        // [valHeads, headDim, headDim]
    device float* outputVectorSeq [[buffer(8)]],    // [seqLen, valHeads*headDim]
    constant uint64_t& aLogOffset [[buffer(9)]],
    constant uint64_t& dtBiasOffset [[buffer(10)]],
    constant uint64_t& normOffset [[buffer(11)]],
    constant uint32_t& numValHeads [[buffer(12)]],  // e.g. 32 or 48
    constant uint32_t& numKeyHeads [[buffer(13)]],  // 16
    constant uint32_t& headDim [[buffer(14)]],      // 128
    constant float& eps [[buffer(15)]],             // 1e-6
    constant uint32_t& seqLen [[buffer(16)]],
    uint headIdx [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    if (headIdx >= numValHeads) return;

    uint32_t keyHeadIdx = headIdx / (numValHeads / numKeyHeads); // e.g. headIdx / 3 for 48/16
    uint32_t headDimVec4 = headDim / 4;
    float invSqrtHeadDim = rsqrt((float)headDim);

    uint32_t qBaseInToken = keyHeadIdx * headDim;
    uint32_t kBaseInToken = (numKeyHeads * headDim) + (keyHeadIdx * headDim);
    uint32_t vBaseInToken = (2 * numKeyHeads * headDim) + (headIdx * headDim);
    uint32_t zBaseInToken = headIdx * headDim;
    uint32_t outBaseInToken = headIdx * headDim;
    uint32_t stateBase = headIdx * headDim * headDim;

    uint32_t qkvStride = (2 * numKeyHeads + numValHeads) * headDim;
    uint32_t zStride = numValHeads * headDim;
    uint32_t aStride = numValHeads;
    uint32_t bStride = numValHeads;
    uint32_t outStride = numValHeads * headDim;

    float aLogVal = read_bf16_unaligned(aLogBuf + aLogOffset + ((uint64_t)headIdx * 2));
    float dtBiasVal = read_bf16_unaligned(dtBiasBuf + dtBiasOffset + ((uint64_t)headIdx * 2));
    float expALog = exp(aLogVal);

    uint32_t row_indices[4];
    uint32_t numLocalRows = 0;
    for (uint32_t i = laneId; i < headDim; i += 32) {
        row_indices[numLocalRows++] = i;
    }

    for (uint32_t p = 0; p < seqLen; p++) {
        uint64_t qkvTokenBase = (uint64_t)p * qkvStride;
        uint64_t zTokenBase   = (uint64_t)p * zStride;
        uint64_t aTokenBase   = (uint64_t)p * aStride;
        uint64_t bTokenBase   = (uint64_t)p * bStride;
        uint64_t outTokenBase = (uint64_t)p * outStride;

        float aVal = aVectorSeq[aTokenBase + headIdx];
        float bVal = bVectorSeq[bTokenBase + headIdx];

        float x = aVal + dtBiasVal;
        float dt = (x > 20.0f) ? x : ((x < -20.0f) ? exp(x) : log(1.0f + exp(x)));
        float alpha = exp(-expALog * dt);
        float beta = 1.0f / (1.0f + exp(-bVal));

        device const float* qkvToken = qkvVectorSeq + qkvTokenBase;
        device const float4* kVec4 = (device const float4*)(qkvToken + kBaseInToken);
        device const float4* qVec4 = (device const float4*)(qkvToken + qBaseInToken);

        float y_local[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float localSumSq = 0.0f;

        for (uint32_t r = 0; r < numLocalRows; r++) {
            uint32_t i = row_indices[r];
            uint32_t sRowBase = stateBase + (i * headDim);
            device float4* sRowVec4 = (device float4*)(stateMatrix + sRowBase);

            float Sk_i = 0.0f;
            for (uint32_t j = 0; j < headDimVec4; j++) {
                Sk_i += dot(sRowVec4[j], kVec4[j]);
            }
            Sk_i *= alpha;

            float v_val = qkvToken[vBaseInToken + i];
            float delta_v_i = beta * (v_val - Sk_i);

            for (uint32_t j = 0; j < headDimVec4; j++) {
                sRowVec4[j] = (sRowVec4[j] * alpha) + (delta_v_i * kVec4[j]);
            }

            float y_i = 0.0f;
            for (uint32_t j = 0; j < headDimVec4; j++) {
                y_i += dot(sRowVec4[j], qVec4[j]);
            }
            y_i *= invSqrtHeadDim;

            y_local[r] = y_i;
            localSumSq += y_i * y_i;
        }

        float headSumSq = simd_sum(localSumSq);
        float rms = rsqrt((headSumSq / (float)headDim) + eps);

        device const float* zToken = zVectorSeq + zTokenBase;
        device float* outToken = outputVectorSeq + outTokenBase;

        for (uint32_t r = 0; r < numLocalRows; r++) {
            uint32_t i = row_indices[r];
            float gamma = read_bf16_unaligned(normBuf + normOffset + ((uint64_t)i * 2));
            float yNorm = y_local[r] * rms * gamma;

            float z = zToken[zBaseInToken + i];
            float sig_z = 1.0f / (1.0f + exp(-z));

            outToken[outBaseInToken + i] = yNorm * sig_z;
        }
    }
}

// ============================================================================
// SIMDgroup Cooperative Compute Kernels (32 Threads per Row Reduction)
// ============================================================================

/// MSL Kernel: 32-Thread SIMDgroup Cooperative BF16 SwiGLU Gate & Up Projections (128-bit Vectorized)
kernel void bf16_swiglu_gate_up_simd(
    device const ushort* rawGateBuffer [[buffer(0)]],
    device const ushort* rawUpBuffer [[buffer(1)]],
    device const float* inputVector [[buffer(2)]],
    device float* intermediateOutput [[buffer(3)]],
    constant uint64_t& gateWeightOffset [[buffer(4)]],
    constant uint64_t& upWeightOffset [[buffer(5)]],
    constant uint32_t& hiddenDim [[buffer(6)]],
    constant uint32_t& intermediateDim [[buffer(7)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint r = tgPos.x;
    if (r >= intermediateDim) return;

    uint64_t gateRowStart = (gateWeightOffset / 2) + ((uint64_t)r * hiddenDim);
    uint64_t upRowStart   = (upWeightOffset / 2) + ((uint64_t)r * hiddenDim);

    device const ushort* g4 = rawGateBuffer + gateRowStart;
    device const ushort* u4 = rawUpBuffer + upRowStart;
    device const float4* in4 = (device const float4*)inputVector;

    float gate_dot = 0.0f;
    float up_dot   = 0.0f;

    uint32_t numChunks = hiddenDim / 8;
    for (uint32_t c = laneId; c < numChunks; c += 32) {
        ushort4 g_lo = load_ushort4_unaligned(g4 + c * 8 + 0);
        ushort4 g_hi = load_ushort4_unaligned(g4 + c * 8 + 4);
        ushort4 u_lo = load_ushort4_unaligned(u4 + c * 8 + 0);
        ushort4 u_hi = load_ushort4_unaligned(u4 + c * 8 + 4);

        float4 in_lo = in4[c * 2 + 0];
        float4 in_hi = in4[c * 2 + 1];

        gate_dot += (bf16_to_fp32(g_lo.x) * in_lo.x) +
                    (bf16_to_fp32(g_lo.y) * in_lo.y) +
                    (bf16_to_fp32(g_lo.z) * in_lo.z) +
                    (bf16_to_fp32(g_lo.w) * in_lo.w) +
                    (bf16_to_fp32(g_hi.x) * in_hi.x) +
                    (bf16_to_fp32(g_hi.y) * in_hi.y) +
                    (bf16_to_fp32(g_hi.z) * in_hi.z) +
                    (bf16_to_fp32(g_hi.w) * in_hi.w);

        up_dot   += (bf16_to_fp32(u_lo.x) * in_lo.x) +
                    (bf16_to_fp32(u_lo.y) * in_lo.y) +
                    (bf16_to_fp32(u_lo.z) * in_lo.z) +
                    (bf16_to_fp32(u_lo.w) * in_lo.w) +
                    (bf16_to_fp32(u_hi.x) * in_hi.x) +
                    (bf16_to_fp32(u_hi.y) * in_hi.y) +
                    (bf16_to_fp32(u_hi.z) * in_hi.z) +
                    (bf16_to_fp32(u_hi.w) * in_hi.w);
    }

    gate_dot = simd_sum(gate_dot);
    up_dot   = simd_sum(up_dot);

    if (laneId == 0) {
        float silu_gate = gate_dot / (1.0f + exp(-gate_dot));
        intermediateOutput[r] = silu_gate * up_dot;
    }
}

/// MSL Kernel: 32-Thread SIMDgroup Cooperative BF16 GeGLU Gate & Up Projections (Spark 2.5: exact GeLU activation)
kernel void bf16_gelu_gate_up_simd(
    device const ushort* rawGateBuffer [[buffer(0)]],
    device const ushort* rawUpBuffer [[buffer(1)]],
    device const float* inputVector [[buffer(2)]],
    device float* intermediateOutput [[buffer(3)]],
    constant uint64_t& gateWeightOffset [[buffer(4)]],
    constant uint64_t& upWeightOffset [[buffer(5)]],
    constant uint32_t& hiddenDim [[buffer(6)]],
    constant uint32_t& intermediateDim [[buffer(7)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint r = tgPos.x;
    if (r >= intermediateDim) return;

    uint64_t gateRowStart = (gateWeightOffset / 2) + ((uint64_t)r * hiddenDim);
    uint64_t upRowStart   = (upWeightOffset / 2) + ((uint64_t)r * hiddenDim);

    device const ushort* g4 = rawGateBuffer + gateRowStart;
    device const ushort* u4 = rawUpBuffer + upRowStart;
    device const float4* in4 = (device const float4*)inputVector;

    float gate_dot = 0.0f;
    float up_dot   = 0.0f;

    uint32_t numChunks = hiddenDim / 8;
    for (uint32_t c = laneId; c < numChunks; c += 32) {
        ushort4 g_lo = load_ushort4_unaligned(g4 + c * 8 + 0);
        ushort4 g_hi = load_ushort4_unaligned(g4 + c * 8 + 4);
        ushort4 u_lo = load_ushort4_unaligned(u4 + c * 8 + 0);
        ushort4 u_hi = load_ushort4_unaligned(u4 + c * 8 + 4);

        float4 in_lo = in4[c * 2 + 0];
        float4 in_hi = in4[c * 2 + 1];

        gate_dot += (bf16_to_fp32(g_lo.x) * in_lo.x) +
                    (bf16_to_fp32(g_lo.y) * in_lo.y) +
                    (bf16_to_fp32(g_lo.z) * in_lo.z) +
                    (bf16_to_fp32(g_lo.w) * in_lo.w) +
                    (bf16_to_fp32(g_hi.x) * in_hi.x) +
                    (bf16_to_fp32(g_hi.y) * in_hi.y) +
                    (bf16_to_fp32(g_hi.z) * in_hi.z) +
                    (bf16_to_fp32(g_hi.w) * in_hi.w);

        up_dot   += (bf16_to_fp32(u_lo.x) * in_lo.x) +
                    (bf16_to_fp32(u_lo.y) * in_lo.y) +
                    (bf16_to_fp32(u_lo.z) * in_lo.z) +
                    (bf16_to_fp32(u_lo.w) * in_lo.w) +
                    (bf16_to_fp32(u_hi.x) * in_hi.x) +
                    (bf16_to_fp32(u_hi.y) * in_hi.y) +
                    (bf16_to_fp32(u_hi.z) * in_hi.z) +
                    (bf16_to_fp32(u_hi.w) * in_hi.w);
    }

    gate_dot = simd_sum(gate_dot);
    up_dot   = simd_sum(up_dot);

    if (laneId == 0) {
        float gelu_gate = 0.5f * gate_dot * (1.0f + erf_approx(gate_dot * 0.70710678118654752440f));
        intermediateOutput[r] = gelu_gate * up_dot;
    }
}

/// MSL Kernel: 32-Thread SIMDgroup Cooperative BF16 SwiGLU Gate & Up Projections (Batched with Token Index Buffer)
kernel void bf16_swiglu_gate_up_batched(
    device const ushort* rawGateBuffer [[buffer(0)]],
    device const ushort* rawUpBuffer [[buffer(1)]],
    device const float* inputVector [[buffer(2)]],
    device float* intermediateOutput [[buffer(3)]],
    constant uint64_t& gateWeightOffset [[buffer(4)]],
    constant uint64_t& upWeightOffset [[buffer(5)]],
    constant uint32_t& hiddenDim [[buffer(6)]],
    constant uint32_t& intermediateDim [[buffer(7)]],
    device const uint32_t* activeTokens [[buffer(8)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint r = tgPos.x;
    uint batchIdx = tgPos.y;
    if (r >= intermediateDim) return;

    uint tokenIdx = activeTokens[batchIdx];

    uint64_t gateRowStart = (gateWeightOffset / 2) + ((uint64_t)r * hiddenDim);
    uint64_t upRowStart   = (upWeightOffset / 2) + ((uint64_t)r * hiddenDim);

    device const ushort* g4 = rawGateBuffer + gateRowStart;
    device const ushort* u4 = rawUpBuffer + upRowStart;
    device const float4* in4 = (device const float4*)(inputVector + ((uint64_t)tokenIdx * hiddenDim));

    float gate_dot = 0.0f;
    float up_dot   = 0.0f;

    uint32_t numChunks = hiddenDim / 8;
    for (uint32_t c = laneId; c < numChunks; c += 32) {
        ushort4 g_lo = load_ushort4_unaligned(g4 + c * 8 + 0);
        ushort4 g_hi = load_ushort4_unaligned(g4 + c * 8 + 4);
        ushort4 u_lo = load_ushort4_unaligned(u4 + c * 8 + 0);
        ushort4 u_hi = load_ushort4_unaligned(u4 + c * 8 + 4);

        float4 in_lo = in4[c * 2 + 0];
        float4 in_hi = in4[c * 2 + 1];

        gate_dot += (bf16_to_fp32(g_lo.x) * in_lo.x) +
                    (bf16_to_fp32(g_lo.y) * in_lo.y) +
                    (bf16_to_fp32(g_lo.z) * in_lo.z) +
                    (bf16_to_fp32(g_lo.w) * in_lo.w) +
                    (bf16_to_fp32(g_hi.x) * in_hi.x) +
                    (bf16_to_fp32(g_hi.y) * in_hi.y) +
                    (bf16_to_fp32(g_hi.z) * in_hi.z) +
                    (bf16_to_fp32(g_hi.w) * in_hi.w);

        up_dot   += (bf16_to_fp32(u_lo.x) * in_lo.x) +
                    (bf16_to_fp32(u_lo.y) * in_lo.y) +
                    (bf16_to_fp32(u_lo.z) * in_lo.z) +
                    (bf16_to_fp32(u_lo.w) * in_lo.w) +
                    (bf16_to_fp32(u_hi.x) * in_hi.x) +
                    (bf16_to_fp32(u_hi.y) * in_hi.y) +
                    (bf16_to_fp32(u_hi.z) * in_hi.z) +
                    (bf16_to_fp32(u_hi.w) * in_hi.w);
    }

    gate_dot = simd_sum(gate_dot);
    up_dot   = simd_sum(up_dot);

    if (laneId == 0) {
        float silu_gate = gate_dot / (1.0f + exp(-gate_dot));
        intermediateOutput[((uint64_t)tokenIdx * intermediateDim) + r] = silu_gate * up_dot;
    }
}

/// MSL Kernel: 32-Thread SIMDgroup Cooperative BF16 GeGLU Gate & Up Projections, Batched with Token Index Buffer (Spark 2.5: exact GeLU activation)
kernel void bf16_gelu_gate_up_batched(
    device const ushort* rawGateBuffer [[buffer(0)]],
    device const ushort* rawUpBuffer [[buffer(1)]],
    device const float* inputVector [[buffer(2)]],
    device float* intermediateOutput [[buffer(3)]],
    constant uint64_t& gateWeightOffset [[buffer(4)]],
    constant uint64_t& upWeightOffset [[buffer(5)]],
    constant uint32_t& hiddenDim [[buffer(6)]],
    constant uint32_t& intermediateDim [[buffer(7)]],
    device const uint32_t* activeTokens [[buffer(8)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint r = tgPos.x;
    uint batchIdx = tgPos.y;
    if (r >= intermediateDim) return;

    uint tokenIdx = activeTokens[batchIdx];

    uint64_t gateRowStart = (gateWeightOffset / 2) + ((uint64_t)r * hiddenDim);
    uint64_t upRowStart   = (upWeightOffset / 2) + ((uint64_t)r * hiddenDim);

    device const ushort* g4 = rawGateBuffer + gateRowStart;
    device const ushort* u4 = rawUpBuffer + upRowStart;
    device const float4* in4 = (device const float4*)(inputVector + ((uint64_t)tokenIdx * hiddenDim));

    float gate_dot = 0.0f;
    float up_dot   = 0.0f;

    uint32_t numChunks = hiddenDim / 8;
    for (uint32_t c = laneId; c < numChunks; c += 32) {
        ushort4 g_lo = load_ushort4_unaligned(g4 + c * 8 + 0);
        ushort4 g_hi = load_ushort4_unaligned(g4 + c * 8 + 4);
        ushort4 u_lo = load_ushort4_unaligned(u4 + c * 8 + 0);
        ushort4 u_hi = load_ushort4_unaligned(u4 + c * 8 + 4);

        float4 in_lo = in4[c * 2 + 0];
        float4 in_hi = in4[c * 2 + 1];

        gate_dot += (bf16_to_fp32(g_lo.x) * in_lo.x) +
                    (bf16_to_fp32(g_lo.y) * in_lo.y) +
                    (bf16_to_fp32(g_lo.z) * in_lo.z) +
                    (bf16_to_fp32(g_lo.w) * in_lo.w) +
                    (bf16_to_fp32(g_hi.x) * in_hi.x) +
                    (bf16_to_fp32(g_hi.y) * in_hi.y) +
                    (bf16_to_fp32(g_hi.z) * in_hi.z) +
                    (bf16_to_fp32(g_hi.w) * in_hi.w);

        up_dot   += (bf16_to_fp32(u_lo.x) * in_lo.x) +
                    (bf16_to_fp32(u_lo.y) * in_lo.y) +
                    (bf16_to_fp32(u_lo.z) * in_lo.z) +
                    (bf16_to_fp32(u_lo.w) * in_lo.w) +
                    (bf16_to_fp32(u_hi.x) * in_hi.x) +
                    (bf16_to_fp32(u_hi.y) * in_hi.y) +
                    (bf16_to_fp32(u_hi.z) * in_hi.z) +
                    (bf16_to_fp32(u_hi.w) * in_hi.w);
    }

    gate_dot = simd_sum(gate_dot);
    up_dot   = simd_sum(up_dot);

    if (laneId == 0) {
        float gelu_gate = 0.5f * gate_dot * (1.0f + erf_approx(gate_dot * 0.70710678118654752440f));
        intermediateOutput[((uint64_t)tokenIdx * intermediateDim) + r] = gelu_gate * up_dot;
    }
}

/// MSL Kernel: 32-Thread SIMDgroup Cooperative BF16 Down-Projection with Weighted Accumulation (128-bit Vectorized)
kernel void bf16_down_proj_accumulate_simd(
    device const ushort* rawDownBuffer [[buffer(0)]],
    device const float* intermediateVector [[buffer(1)]],
    device float* outputAccumulator [[buffer(2)]],
    constant uint64_t& downWeightOffset [[buffer(3)]],
    constant uint32_t& intermediateDim [[buffer(4)]],
    constant uint32_t& hiddenDim [[buffer(5)]],
    constant float& routingWeight [[buffer(6)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint d = tgPos.x;
    if (d >= hiddenDim) return;

    uint64_t downRowStart = (downWeightOffset / 2) + ((uint64_t)d * intermediateDim);
    device const ushort* d4 = rawDownBuffer + downRowStart;
    device const float4* in4 = (device const float4*)intermediateVector;

    float down_dot = 0.0f;
    uint32_t numChunks = intermediateDim / 8;

    for (uint32_t c = laneId; c < numChunks; c += 32) {
        ushort4 d_lo = load_ushort4_unaligned(d4 + c * 8 + 0);
        ushort4 d_hi = load_ushort4_unaligned(d4 + c * 8 + 4);
        float4 in_lo = in4[c * 2 + 0];
        float4 in_hi = in4[c * 2 + 1];

        down_dot += (bf16_to_fp32(d_lo.x) * in_lo.x) +
                    (bf16_to_fp32(d_lo.y) * in_lo.y) +
                    (bf16_to_fp32(d_lo.z) * in_lo.z) +
                    (bf16_to_fp32(d_lo.w) * in_lo.w) +
                    (bf16_to_fp32(d_hi.x) * in_hi.x) +
                    (bf16_to_fp32(d_hi.y) * in_hi.y) +
                    (bf16_to_fp32(d_hi.z) * in_hi.z) +
                    (bf16_to_fp32(d_hi.w) * in_hi.w);
    }

    down_dot = simd_sum(down_dot);

    if (laneId == 0) {
        outputAccumulator[d] += routingWeight * down_dot;
    }
}

/// MSL Kernel: 32-Thread SIMDgroup Cooperative BF16 Down-Projection with Weighted Accumulation (Batched)
kernel void bf16_down_proj_accumulate_batched(
    device const ushort* rawDownBuffer [[buffer(0)]],
    device const float* intermediateVector [[buffer(1)]],
    device float* outputAccumulator [[buffer(2)]],
    constant uint64_t& downWeightOffset [[buffer(3)]],
    constant uint32_t& intermediateDim [[buffer(4)]],
    constant uint32_t& hiddenDim [[buffer(5)]],
    constant float& defaultRoutingWeight [[buffer(6)]],
    device const uint32_t* activeTokens [[buffer(7)]],
    device const float* activeWeights [[buffer(8)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint d = tgPos.x;
    uint batchIdx = tgPos.y;
    if (d >= hiddenDim) return;

    uint tokenIdx = activeTokens[batchIdx];
    float routingWeight = activeWeights[batchIdx];

    uint64_t downRowStart = (downWeightOffset / 2) + ((uint64_t)d * intermediateDim);
    device const ushort* d4 = rawDownBuffer + downRowStart;
    device const float4* in4 = (device const float4*)(intermediateVector + ((uint64_t)tokenIdx * intermediateDim));

    float down_dot = 0.0f;
    uint32_t numChunks = intermediateDim / 8;

    for (uint32_t c = laneId; c < numChunks; c += 32) {
        ushort4 d_lo = load_ushort4_unaligned(d4 + c * 8 + 0);
        ushort4 d_hi = load_ushort4_unaligned(d4 + c * 8 + 4);
        float4 in_lo = in4[c * 2 + 0];
        float4 in_hi = in4[c * 2 + 1];

        down_dot += (bf16_to_fp32(d_lo.x) * in_lo.x) +
                    (bf16_to_fp32(d_lo.y) * in_lo.y) +
                    (bf16_to_fp32(d_lo.z) * in_lo.z) +
                    (bf16_to_fp32(d_lo.w) * in_lo.w) +
                    (bf16_to_fp32(d_hi.x) * in_hi.x) +
                    (bf16_to_fp32(d_hi.y) * in_hi.y) +
                    (bf16_to_fp32(d_hi.z) * in_hi.z) +
                    (bf16_to_fp32(d_hi.w) * in_hi.w);
    }

    down_dot = simd_sum(down_dot);

    if (laneId == 0) {
        outputAccumulator[((uint64_t)tokenIdx * hiddenDim) + d] += routingWeight * down_dot;
    }
}

/// MSL Kernel: 32-Thread SIMDgroup Cooperative BF16 GEMV (out = W * x) (128-bit Vectorized)
/// Supports 2D batched grid (outDim, batchSize, 1) with threadgroup (32, 1, 1)
kernel void bf16_gemv_simd(
    device const ushort* rawWeightBuffer [[buffer(0)]],
    device const float* inputVector [[buffer(1)]],
    device float* outputVector [[buffer(2)]],
    constant uint64_t& weightOffset [[buffer(3)]],
    constant uint32_t& inDim [[buffer(4)]],
    constant uint32_t& outDim [[buffer(5)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint row = tgPos.x;
    uint tokenIdx = tgPos.y;
    if (row >= outDim) return;

    uint64_t rowWeightStart = (weightOffset / 2) + ((uint64_t)row * inDim);
    device const ushort* wRow = rawWeightBuffer + rowWeightStart;
    device const float4* in4 = (device const float4*)(inputVector + ((uint64_t)tokenIdx * inDim));

    float dot = 0.0f;
    uint32_t numChunks = inDim / 8;

    for (uint32_t c = laneId; c < numChunks; c += 32) {
        float4 in_lo = in4[c * 2 + 0];
        float4 in_hi = in4[c * 2 + 1];
        uint32_t wb = c * 8;

        dot += (bf16_to_fp32(wRow[wb + 0]) * in_lo.x) +
               (bf16_to_fp32(wRow[wb + 1]) * in_lo.y) +
               (bf16_to_fp32(wRow[wb + 2]) * in_lo.z) +
               (bf16_to_fp32(wRow[wb + 3]) * in_lo.w) +
               (bf16_to_fp32(wRow[wb + 4]) * in_hi.x) +
               (bf16_to_fp32(wRow[wb + 5]) * in_hi.y) +
               (bf16_to_fp32(wRow[wb + 6]) * in_hi.z) +
               (bf16_to_fp32(wRow[wb + 7]) * in_hi.w);
    }

    dot = simd_sum(dot);

    if (laneId == 0) {
        outputVector[((uint64_t)tokenIdx * outDim) + row] = dot;
    }
}

/// MSL Kernel: 32-Thread SIMDgroup Cooperative FP8 SwiGLU Gate & Up Projections
kernel void fp8_swiglu_gate_up_simd(
    device const uchar* rawGateBuffer [[buffer(0)]],
    device const uchar* rawUpBuffer [[buffer(1)]],
    device const float* inputVector [[buffer(2)]],
    device float* intermediateOutput [[buffer(3)]],
    device const ushort* rawGateScaleBuffer [[buffer(4)]],
    device const ushort* rawUpScaleBuffer [[buffer(5)]],
    constant uint64_t& gateWeightOffset [[buffer(6)]],
    constant uint64_t& gateScaleOffset [[buffer(7)]],
    constant uint64_t& upWeightOffset [[buffer(8)]],
    constant uint64_t& upScaleOffset [[buffer(9)]],
    constant uint32_t& hiddenDim [[buffer(10)]],
    constant uint32_t& intermediateDim [[buffer(11)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint r = tgPos.x;
    if (r >= intermediateDim) return;

    float gateScale = bf16_to_fp32(rawGateScaleBuffer[(gateScaleOffset / 2) + r]);
    float upScale   = bf16_to_fp32(rawUpScaleBuffer[(upScaleOffset / 2) + r]);

    device const uchar* gRow = rawGateBuffer + gateWeightOffset + ((uint64_t)r * hiddenDim);
    device const uchar* uRow = rawUpBuffer + upWeightOffset + ((uint64_t)r * hiddenDim);
    device const float* inPtr = inputVector;

    float gate_dot = 0.0f;
    float up_dot   = 0.0f;

    for (uint32_t baseD = laneId * 8; baseD < hiddenDim; baseD += 32 * 8) {
        uchar4 g4_0 = *(device const uchar4*)(gRow + baseD);
        uchar4 g4_1 = *(device const uchar4*)(gRow + baseD + 4);
        uchar4 u4_0 = *(device const uchar4*)(uRow + baseD);
        uchar4 u4_1 = *(device const uchar4*)(uRow + baseD + 4);
        float4 in4_0 = *(device const float4*)(inPtr + baseD);
        float4 in4_1 = *(device const float4*)(inPtr + baseD + 4);

        gate_dot += (unpack_e4m3(g4_0.x) * in4_0.x) + (unpack_e4m3(g4_0.y) * in4_0.y) +
                    (unpack_e4m3(g4_1.x) * in4_1.x) + (unpack_e4m3(g4_1.y) * in4_1.y) +
                    (unpack_e4m3(g4_0.z) * in4_0.z) + (unpack_e4m3(g4_0.w) * in4_0.w) +
                    (unpack_e4m3(g4_1.z) * in4_1.z) + (unpack_e4m3(g4_1.w) * in4_1.w);

        up_dot   += (unpack_e4m3(u4_0.x) * in4_0.x) + (unpack_e4m3(u4_0.y) * in4_0.y) +
                    (unpack_e4m3(u4_1.x) * in4_1.x) + (unpack_e4m3(u4_1.y) * in4_1.y) +
                    (unpack_e4m3(u4_0.z) * in4_0.z) + (unpack_e4m3(u4_0.w) * in4_0.w) +
                    (unpack_e4m3(u4_1.z) * in4_1.z) + (unpack_e4m3(u4_1.w) * in4_1.w);
    }

    gate_dot = simd_sum(gate_dot);
    up_dot   = simd_sum(up_dot);

    if (laneId == 0) {
        float finalGate = gate_dot * gateScale;
        float finalUp   = up_dot * upScale;
        float silu_gate = finalGate / (1.0f + exp(-finalGate));
        intermediateOutput[r] = silu_gate * finalUp;
    }
}

/// MSL Kernel: 32-Thread SIMDgroup Cooperative FP8 SwiGLU Gate & Up Projections (Batched with Token Index Buffer)
kernel void fp8_swiglu_gate_up_batched(
    device const uchar* rawGateBuffer [[buffer(0)]],
    device const uchar* rawUpBuffer [[buffer(1)]],
    device const float* inputVector [[buffer(2)]],
    device float* intermediateOutput [[buffer(3)]],
    device const ushort* rawGateScaleBuffer [[buffer(4)]],
    device const ushort* rawUpScaleBuffer [[buffer(5)]],
    constant uint64_t& gateWeightOffset [[buffer(6)]],
    constant uint64_t& gateScaleOffset [[buffer(7)]],
    constant uint64_t& upWeightOffset [[buffer(8)]],
    constant uint64_t& upScaleOffset [[buffer(9)]],
    constant uint32_t& hiddenDim [[buffer(10)]],
    constant uint32_t& intermediateDim [[buffer(11)]],
    device const uint32_t* activeTokens [[buffer(12)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint r = tgPos.x;
    uint batchIdx = tgPos.y;
    if (r >= intermediateDim) return;

    uint tokenIdx = activeTokens[batchIdx];

    float gateScale = bf16_to_fp32(rawGateScaleBuffer[(gateScaleOffset / 2) + r]);
    float upScale   = bf16_to_fp32(rawUpScaleBuffer[(upScaleOffset / 2) + r]);

    device const uchar* gRow = rawGateBuffer + gateWeightOffset + ((uint64_t)r * hiddenDim);
    device const uchar* uRow = rawUpBuffer + upWeightOffset + ((uint64_t)r * hiddenDim);
    device const float* inPtr = inputVector + ((uint64_t)tokenIdx * hiddenDim);

    float gate_dot = 0.0f;
    float up_dot   = 0.0f;

    for (uint32_t baseD = laneId * 8; baseD < hiddenDim; baseD += 32 * 8) {
        uchar4 g4_0 = *(device const uchar4*)(gRow + baseD);
        uchar4 g4_1 = *(device const uchar4*)(gRow + baseD + 4);
        uchar4 u4_0 = *(device const uchar4*)(uRow + baseD);
        uchar4 u4_1 = *(device const uchar4*)(uRow + baseD + 4);
        float4 in4_0 = *(device const float4*)(inPtr + baseD);
        float4 in4_1 = *(device const float4*)(inPtr + baseD + 4);

        gate_dot += (unpack_e4m3(g4_0.x) * in4_0.x) + (unpack_e4m3(g4_0.y) * in4_0.y) +
                    (unpack_e4m3(g4_1.x) * in4_1.x) + (unpack_e4m3(g4_1.y) * in4_1.y) +
                    (unpack_e4m3(g4_0.z) * in4_0.z) + (unpack_e4m3(g4_0.w) * in4_0.w) +
                    (unpack_e4m3(g4_1.z) * in4_1.z) + (unpack_e4m3(g4_1.w) * in4_1.w);

        up_dot   += (unpack_e4m3(u4_0.x) * in4_0.x) + (unpack_e4m3(u4_0.y) * in4_0.y) +
                    (unpack_e4m3(u4_1.x) * in4_1.x) + (unpack_e4m3(u4_1.y) * in4_1.y) +
                    (unpack_e4m3(u4_0.z) * in4_0.z) + (unpack_e4m3(u4_0.w) * in4_0.w) +
                    (unpack_e4m3(u4_1.z) * in4_1.z) + (unpack_e4m3(u4_1.w) * in4_1.w);
    }

    gate_dot = simd_sum(gate_dot);
    up_dot   = simd_sum(up_dot);

    if (laneId == 0) {
        float finalGate = gate_dot * gateScale;
        float finalUp   = up_dot * upScale;
        float silu_gate = finalGate / (1.0f + exp(-finalGate));
        intermediateOutput[((uint64_t)tokenIdx * intermediateDim) + r] = silu_gate * finalUp;
    }
}

/// MSL Kernel: 32-Thread SIMDgroup Cooperative FP8 Down-Projection with Weighted Accumulation
kernel void fp8_down_proj_accumulate_simd(
    device const uchar* rawDownBuffer [[buffer(0)]],
    device const float* intermediateVector [[buffer(1)]],
    device float* outputAccumulator [[buffer(2)]],
    device const ushort* rawDownScaleBuffer [[buffer(3)]],
    constant uint64_t& downWeightOffset [[buffer(4)]],
    constant uint64_t& downScaleOffset [[buffer(5)]],
    constant uint32_t& intermediateDim [[buffer(6)]],
    constant uint32_t& hiddenDim [[buffer(7)]],
    constant float& routingWeight [[buffer(8)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint d = tgPos.x;
    if (d >= hiddenDim) return;

    float downScale = bf16_to_fp32(rawDownScaleBuffer[(downScaleOffset / 2) + d]);
    device const uchar* dRow = rawDownBuffer + downWeightOffset + ((uint64_t)d * intermediateDim);
    device const float* interPtr = intermediateVector;

    float down_dot = 0.0f;
    for (uint32_t baseI = laneId * 8; baseI < intermediateDim; baseI += 32 * 8) {
        uchar4 d4_0 = *(device const uchar4*)(dRow + baseI);
        uchar4 d4_1 = *(device const uchar4*)(dRow + baseI + 4);
        float4 in4_0 = *(device const float4*)(interPtr + baseI);
        float4 in4_1 = *(device const float4*)(interPtr + baseI + 4);

        down_dot += (unpack_e4m3(d4_0.x) * in4_0.x) + (unpack_e4m3(d4_0.y) * in4_0.y) +
                    (unpack_e4m3(d4_1.x) * in4_1.x) + (unpack_e4m3(d4_1.y) * in4_1.y) +
                    (unpack_e4m3(d4_0.z) * in4_0.z) + (unpack_e4m3(d4_0.w) * in4_0.w) +
                    (unpack_e4m3(d4_1.z) * in4_1.z) + (unpack_e4m3(d4_1.w) * in4_1.w);
    }

    down_dot = simd_sum(down_dot);

    if (laneId == 0) {
        outputAccumulator[d] += routingWeight * (down_dot * downScale);
    }
}

/// MSL Kernel: 32-Thread SIMDgroup Cooperative FP8 Down-Projection with Weighted Accumulation (Batched)
kernel void fp8_down_proj_accumulate_batched(
    device const uchar* rawDownBuffer [[buffer(0)]],
    device const float* intermediateVector [[buffer(1)]],
    device float* outputAccumulator [[buffer(2)]],
    device const ushort* rawDownScaleBuffer [[buffer(3)]],
    constant uint64_t& downWeightOffset [[buffer(4)]],
    constant uint64_t& downScaleOffset [[buffer(5)]],
    constant uint32_t& intermediateDim [[buffer(6)]],
    constant uint32_t& hiddenDim [[buffer(7)]],
    constant float& defaultRoutingWeight [[buffer(8)]],
    device const uint32_t* activeTokens [[buffer(9)]],
    device const float* activeWeights [[buffer(10)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint d = tgPos.x;
    uint batchIdx = tgPos.y;
    if (d >= hiddenDim) return;

    uint tokenIdx = activeTokens[batchIdx];
    float routingWeight = activeWeights[batchIdx];

    float downScale = bf16_to_fp32(rawDownScaleBuffer[(downScaleOffset / 2) + d]);
    device const uchar* dRow = rawDownBuffer + downWeightOffset + ((uint64_t)d * intermediateDim);
    device const float* interPtr = intermediateVector + ((uint64_t)tokenIdx * intermediateDim);

    float down_dot = 0.0f;
    for (uint32_t baseI = laneId * 8; baseI < intermediateDim; baseI += 32 * 8) {
        uchar4 d4_0 = *(device const uchar4*)(dRow + baseI);
        uchar4 d4_1 = *(device const uchar4*)(dRow + baseI + 4);
        float4 in4_0 = *(device const float4*)(interPtr + baseI);
        float4 in4_1 = *(device const float4*)(interPtr + baseI + 4);

        down_dot += (unpack_e4m3(d4_0.x) * in4_0.x) + (unpack_e4m3(d4_0.y) * in4_0.y) +
                    (unpack_e4m3(d4_1.x) * in4_1.x) + (unpack_e4m3(d4_1.y) * in4_1.y) +
                    (unpack_e4m3(d4_0.z) * in4_0.z) + (unpack_e4m3(d4_0.w) * in4_0.w) +
                    (unpack_e4m3(d4_1.z) * in4_1.z) + (unpack_e4m3(d4_1.w) * in4_1.w);
    }

    down_dot = simd_sum(down_dot);

    if (laneId == 0) {
        outputAccumulator[((uint64_t)tokenIdx * hiddenDim) + d] += routingWeight * (down_dot * downScale);
    }
}

/// MSL Kernel: 32-Thread SIMDgroup Cooperative 2D 128x128 Block-Scaled FP8 SwiGLU Gate & Up Projections
kernel void fp8_block_swiglu_gate_up_simd(
    device const uchar* rawGateBuffer [[buffer(0)]],
    device const uchar* rawUpBuffer [[buffer(1)]],
    device const float* inputVector [[buffer(2)]],
    device float* intermediateOutput [[buffer(3)]],
    device const ushort* rawGateScaleBuffer [[buffer(4)]],
    device const ushort* rawUpScaleBuffer [[buffer(5)]],
    constant uint64_t& gateWeightOffset [[buffer(6)]],
    constant uint64_t& gateScaleOffset [[buffer(7)]],
    constant uint64_t& upWeightOffset [[buffer(8)]],
    constant uint64_t& upScaleOffset [[buffer(9)]],
    constant uint32_t& hiddenDim [[buffer(10)]],
    constant uint32_t& intermediateDim [[buffer(11)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint r = tgPos.x;
    if (r >= intermediateDim) return;

    // Block-wise 128x128 scale indexing: scale matrix shape [intermediateDim / 128, hiddenDim / 128]
    uint32_t numBlocksK = hiddenDim / 128;
    uint32_t blockR = r / 128;
    uint32_t scaleRowBase = blockR * numBlocksK;

    device const uchar* gRow = rawGateBuffer + gateWeightOffset + ((uint64_t)r * hiddenDim);
    device const uchar* uRow = rawUpBuffer + upWeightOffset + ((uint64_t)r * hiddenDim);
    device const float* inPtr = inputVector;

    float gate_dot = 0.0f;
    float up_dot   = 0.0f;

    for (uint32_t baseD = laneId * 8; baseD < hiddenDim; baseD += 32 * 8) {
        uint32_t blockK = baseD / 128;
        float gScale = bf16_to_fp32(rawGateScaleBuffer[(gateScaleOffset / 2) + scaleRowBase + blockK]);
        float uScale = bf16_to_fp32(rawUpScaleBuffer[(upScaleOffset / 2) + scaleRowBase + blockK]);

        uchar4 g4_0 = *(device const uchar4*)(gRow + baseD);
        uchar4 g4_1 = *(device const uchar4*)(gRow + baseD + 4);
        uchar4 u4_0 = *(device const uchar4*)(uRow + baseD);
        uchar4 u4_1 = *(device const uchar4*)(uRow + baseD + 4);
        float4 in4_0 = *(device const float4*)(inPtr + baseD);
        float4 in4_1 = *(device const float4*)(inPtr + baseD + 4);

        float g_chunk = (unpack_e4m3(g4_0.x) * in4_0.x) + (unpack_e4m3(g4_0.y) * in4_0.y) +
                        (unpack_e4m3(g4_1.x) * in4_1.x) + (unpack_e4m3(g4_1.y) * in4_1.y) +
                        (unpack_e4m3(g4_0.z) * in4_0.z) + (unpack_e4m3(g4_0.w) * in4_0.w) +
                        (unpack_e4m3(g4_1.z) * in4_1.z) + (unpack_e4m3(g4_1.w) * in4_1.w);

        float u_chunk = (unpack_e4m3(u4_0.x) * in4_0.x) + (unpack_e4m3(u4_0.y) * in4_0.y) +
                        (unpack_e4m3(u4_1.x) * in4_1.x) + (unpack_e4m3(u4_1.y) * in4_1.y) +
                        (unpack_e4m3(u4_0.z) * in4_0.z) + (unpack_e4m3(u4_0.w) * in4_0.w) +
                        (unpack_e4m3(u4_1.z) * in4_1.z) + (unpack_e4m3(u4_1.w) * in4_1.w);

        gate_dot += g_chunk * gScale;
        up_dot   += u_chunk * uScale;
    }

    gate_dot = simd_sum(gate_dot);
    up_dot   = simd_sum(up_dot);

    if (laneId == 0) {
        float finalGate = gate_dot;
        float finalUp   = up_dot;
        float silu_gate = finalGate / (1.0f + exp(-finalGate));
        intermediateOutput[r] = silu_gate * finalUp;
    }
}

/// MSL Kernel: 32-Thread SIMDgroup Cooperative 2D 128x128 Block-Scaled FP8 SwiGLU Gate & Up Projections (Batched)
kernel void fp8_block_swiglu_gate_up_batched(
    device const uchar* rawGateBuffer [[buffer(0)]],
    device const uchar* rawUpBuffer [[buffer(1)]],
    device const float* inputVector [[buffer(2)]],
    device float* intermediateOutput [[buffer(3)]],
    device const ushort* rawGateScaleBuffer [[buffer(4)]],
    device const ushort* rawUpScaleBuffer [[buffer(5)]],
    constant uint64_t& gateWeightOffset [[buffer(6)]],
    constant uint64_t& gateScaleOffset [[buffer(7)]],
    constant uint64_t& upWeightOffset [[buffer(8)]],
    constant uint64_t& upScaleOffset [[buffer(9)]],
    constant uint32_t& hiddenDim [[buffer(10)]],
    constant uint32_t& intermediateDim [[buffer(11)]],
    device const uint32_t* activeTokens [[buffer(12)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint r = tgPos.x;
    uint batchIdx = tgPos.y;
    if (r >= intermediateDim) return;

    uint tokenIdx = activeTokens[batchIdx];

    uint32_t numBlocksK = hiddenDim / 128;
    uint32_t blockR = r / 128;
    uint32_t scaleRowBase = blockR * numBlocksK;

    device const uchar* gRow = rawGateBuffer + gateWeightOffset + ((uint64_t)r * hiddenDim);
    device const uchar* uRow = rawUpBuffer + upWeightOffset + ((uint64_t)r * hiddenDim);
    device const float* inPtr = inputVector + ((uint64_t)tokenIdx * hiddenDim);

    float gate_dot = 0.0f;
    float up_dot   = 0.0f;

    for (uint32_t baseD = laneId * 8; baseD < hiddenDim; baseD += 32 * 8) {
        uint32_t blockK = baseD / 128;
        float gScale = bf16_to_fp32(rawGateScaleBuffer[(gateScaleOffset / 2) + scaleRowBase + blockK]);
        float uScale = bf16_to_fp32(rawUpScaleBuffer[(upScaleOffset / 2) + scaleRowBase + blockK]);

        uchar4 g4_0 = *(device const uchar4*)(gRow + baseD);
        uchar4 g4_1 = *(device const uchar4*)(gRow + baseD + 4);
        uchar4 u4_0 = *(device const uchar4*)(uRow + baseD);
        uchar4 u4_1 = *(device const uchar4*)(uRow + baseD + 4);
        float4 in4_0 = *(device const float4*)(inPtr + baseD);
        float4 in4_1 = *(device const float4*)(inPtr + baseD + 4);

        float g_chunk = (unpack_e4m3(g4_0.x) * in4_0.x) + (unpack_e4m3(g4_0.y) * in4_0.y) +
                        (unpack_e4m3(g4_1.x) * in4_1.x) + (unpack_e4m3(g4_1.y) * in4_1.y) +
                        (unpack_e4m3(g4_0.z) * in4_0.z) + (unpack_e4m3(g4_0.w) * in4_0.w) +
                        (unpack_e4m3(g4_1.z) * in4_1.z) + (unpack_e4m3(g4_1.w) * in4_1.w);

        float u_chunk = (unpack_e4m3(u4_0.x) * in4_0.x) + (unpack_e4m3(u4_0.y) * in4_0.y) +
                        (unpack_e4m3(u4_1.x) * in4_1.x) + (unpack_e4m3(u4_1.y) * in4_1.y) +
                        (unpack_e4m3(u4_0.z) * in4_0.z) + (unpack_e4m3(u4_0.w) * in4_0.w) +
                        (unpack_e4m3(u4_1.z) * in4_1.z) + (unpack_e4m3(u4_1.w) * in4_1.w);

        gate_dot += g_chunk * gScale;
        up_dot   += u_chunk * uScale;
    }

    gate_dot = simd_sum(gate_dot);
    up_dot   = simd_sum(up_dot);

    if (laneId == 0) {
        float finalGate = gate_dot;
        float finalUp   = up_dot;
        float silu_gate = finalGate / (1.0f + exp(-finalGate));
        intermediateOutput[((uint64_t)tokenIdx * intermediateDim) + r] = silu_gate * finalUp;
    }
}

/// MSL Kernel: 32-Thread SIMDgroup Cooperative 2D 128x128 Block-Scaled FP8 Down-Projection with Weighted Accumulation
kernel void fp8_block_down_proj_accumulate_simd(
    device const uchar* rawDownBuffer [[buffer(0)]],
    device const float* intermediateVector [[buffer(1)]],
    device float* outputAccumulator [[buffer(2)]],
    device const ushort* rawDownScaleBuffer [[buffer(3)]],
    constant uint64_t& downWeightOffset [[buffer(4)]],
    constant uint64_t& downScaleOffset [[buffer(5)]],
    constant uint32_t& intermediateDim [[buffer(6)]],
    constant uint32_t& hiddenDim [[buffer(7)]],
    constant float& routingWeight [[buffer(8)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint d = tgPos.x;
    if (d >= hiddenDim) return;

    // Block-wise 128x128 scale indexing: scale matrix shape [hiddenDim / 128, intermediateDim / 128]
    uint32_t numBlocksI = intermediateDim / 128;
    uint32_t blockD = d / 128;
    uint32_t scaleRowBase = blockD * numBlocksI;

    device const uchar* dRow = rawDownBuffer + downWeightOffset + ((uint64_t)d * intermediateDim);
    device const float* interPtr = intermediateVector;

    float down_dot = 0.0f;
    for (uint32_t baseI = laneId * 8; baseI < intermediateDim; baseI += 32 * 8) {
        uint32_t blockI = baseI / 128;
        float dScale = bf16_to_fp32(rawDownScaleBuffer[(downScaleOffset / 2) + scaleRowBase + blockI]);

        uchar4 d4_0 = *(device const uchar4*)(dRow + baseI);
        uchar4 d4_1 = *(device const uchar4*)(dRow + baseI + 4);
        float4 in4_0 = *(device const float4*)(interPtr + baseI);
        float4 in4_1 = *(device const float4*)(interPtr + baseI + 4);

        float d_chunk = (unpack_e4m3(d4_0.x) * in4_0.x) + (unpack_e4m3(d4_0.y) * in4_0.y) +
                        (unpack_e4m3(d4_1.x) * in4_1.x) + (unpack_e4m3(d4_1.y) * in4_1.y) +
                        (unpack_e4m3(d4_0.z) * in4_0.z) + (unpack_e4m3(d4_0.w) * in4_0.w) +
                        (unpack_e4m3(d4_1.z) * in4_1.z) + (unpack_e4m3(d4_1.w) * in4_1.w);

        down_dot += d_chunk * dScale;
    }

    down_dot = simd_sum(down_dot);

    if (laneId == 0) {
        outputAccumulator[d] += routingWeight * down_dot;
    }
}

/// MSL Kernel: 32-Thread SIMDgroup Cooperative 2D 128x128 Block-Scaled FP8 Down-Projection with Weighted Accumulation (Batched)
kernel void fp8_block_down_proj_accumulate_batched(
    device const uchar* rawDownBuffer [[buffer(0)]],
    device const float* intermediateVector [[buffer(1)]],
    device float* outputAccumulator [[buffer(2)]],
    device const ushort* rawDownScaleBuffer [[buffer(3)]],
    constant uint64_t& downWeightOffset [[buffer(4)]],
    constant uint64_t& downScaleOffset [[buffer(5)]],
    constant uint32_t& intermediateDim [[buffer(6)]],
    constant uint32_t& hiddenDim [[buffer(7)]],
    constant float& defaultRoutingWeight [[buffer(8)]],
    device const uint32_t* activeTokens [[buffer(9)]],
    device const float* activeWeights [[buffer(10)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint d = tgPos.x;
    uint batchIdx = tgPos.y;
    if (d >= hiddenDim) return;

    uint tokenIdx = activeTokens[batchIdx];
    float routingWeight = activeWeights[batchIdx];

    uint32_t numBlocksI = intermediateDim / 128;
    uint32_t blockD = d / 128;
    uint32_t scaleRowBase = blockD * numBlocksI;

    device const uchar* dRow = rawDownBuffer + downWeightOffset + ((uint64_t)d * intermediateDim);
    device const float* interPtr = intermediateVector + ((uint64_t)tokenIdx * intermediateDim);

    float down_dot = 0.0f;
    for (uint32_t baseI = laneId * 8; baseI < intermediateDim; baseI += 32 * 8) {
        uint32_t blockI = baseI / 128;
        float dScale = bf16_to_fp32(rawDownScaleBuffer[(downScaleOffset / 2) + scaleRowBase + blockI]);

        uchar4 d4_0 = *(device const uchar4*)(dRow + baseI);
        uchar4 d4_1 = *(device const uchar4*)(dRow + baseI + 4);
        float4 in4_0 = *(device const float4*)(interPtr + baseI);
        float4 in4_1 = *(device const float4*)(interPtr + baseI + 4);

        float d_chunk = (unpack_e4m3(d4_0.x) * in4_0.x) + (unpack_e4m3(d4_0.y) * in4_0.y) +
                        (unpack_e4m3(d4_1.x) * in4_1.x) + (unpack_e4m3(d4_1.y) * in4_1.y) +
                        (unpack_e4m3(d4_0.z) * in4_0.z) + (unpack_e4m3(d4_0.w) * in4_0.w) +
                        (unpack_e4m3(d4_1.z) * in4_1.z) + (unpack_e4m3(d4_1.w) * in4_1.w);

        down_dot += d_chunk * dScale;
    }

    down_dot = simd_sum(down_dot);

    if (laneId == 0) {
        outputAccumulator[((uint64_t)tokenIdx * hiddenDim) + d] += routingWeight * down_dot;
    }
}

// ============================================================================
// Q4 (4-Bit Affine) SIMDgroup Cooperative Compute Kernels
// ============================================================================

/// MSL Kernel: SIMDgroup Cooperative Q4 Affine SwiGLU Gate & Up Projections (128-bit Vectorized)
kernel void q4_swiglu_gate_up(
    device const uchar* rawGateWeight [[buffer(0)]],
    device const uchar* rawGateScales [[buffer(1)]],
    device const uchar* rawGateBiases [[buffer(2)]],
    device const uchar* rawUpWeight [[buffer(3)]],
    device const uchar* rawUpScales [[buffer(4)]],
    device const uchar* rawUpBiases [[buffer(5)]],
    device const float* inputVector [[buffer(6)]],
    device float* intermediateOutput [[buffer(7)]],
    constant uint64_t& gateWeightOffset [[buffer(8)]],
    constant uint64_t& gateScaleOffset [[buffer(9)]],
    constant uint64_t& gateBiasOffset [[buffer(10)]],
    constant uint64_t& upWeightOffset [[buffer(11)]],
    constant uint64_t& upScaleOffset [[buffer(12)]],
    constant uint64_t& upBiasOffset [[buffer(13)]],
    constant uint32_t& hiddenDim [[buffer(14)]],
    constant uint32_t& intermediateDim [[buffer(15)]],
    constant uint32_t& groupSize [[buffer(16)]],
    uint r [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    if (r >= intermediateDim) return;

    uint32_t numGroups = hiddenDim / groupSize;
    device const uchar* gWRow = rawGateWeight + gateWeightOffset + ((uint64_t)r * (hiddenDim / 8) * 4);
    device const uchar* gSRow = rawGateScales + gateScaleOffset + ((uint64_t)r * numGroups * 2);
    device const uchar* gBRow = rawGateBiases + gateBiasOffset + ((uint64_t)r * numGroups * 2);

    device const uchar* uWRow = rawUpWeight + upWeightOffset + ((uint64_t)r * (hiddenDim / 8) * 4);
    device const uchar* uSRow = rawUpScales + upScaleOffset + ((uint64_t)r * numGroups * 2);
    device const uchar* uBRow = rawUpBiases + upBiasOffset + ((uint64_t)r * numGroups * 2);

    float gate_sum = 0.0f;
    float up_sum   = 0.0f;

    uint32_t numU32 = hiddenDim / 8;
    for (uint32_t i = laneId; i < numU32; i += 32) {
        uint32_t col = i * 8;
        uint32_t gIdx = col / groupSize;

        float gScale = read_bf16_unaligned(gSRow + gIdx * 2);
        float gBias  = read_bf16_unaligned(gBRow + gIdx * 2);
        float uScale = read_bf16_unaligned(uSRow + gIdx * 2);
        float uBias  = read_bf16_unaligned(uBRow + gIdx * 2);

        uint32_t gU32 = read_u32_unaligned(gWRow + i * 4);
        uint32_t uU32 = read_u32_unaligned(uWRow + i * 4);

        float4 in4_0 = *(device const float4*)(inputVector + col);
        float4 in4_1 = *(device const float4*)(inputVector + col + 4);

        float4 gw0_3 = float4(float(gU32 & 0x0F), float((gU32 >> 4) & 0x0F), float((gU32 >> 8) & 0x0F), float((gU32 >> 12) & 0x0F));
        float4 gw4_7 = float4(float((gU32 >> 16) & 0x0F), float((gU32 >> 20) & 0x0F), float((gU32 >> 24) & 0x0F), float((gU32 >> 28) & 0x0F));

        float4 uw0_3 = float4(float(uU32 & 0x0F), float((uU32 >> 4) & 0x0F), float((uU32 >> 8) & 0x0F), float((uU32 >> 12) & 0x0F));
        float4 uw4_7 = float4(float((uU32 >> 16) & 0x0F), float((uU32 >> 20) & 0x0F), float((uU32 >> 24) & 0x0F), float((uU32 >> 28) & 0x0F));

        float gDot = dot(gw0_3, in4_0) + dot(gw4_7, in4_1);
        float uDot = dot(uw0_3, in4_0) + dot(uw4_7, in4_1);
        float xSum = (in4_0.x + in4_0.y + in4_0.z + in4_0.w) + (in4_1.x + in4_1.y + in4_1.z + in4_1.w);

        gate_sum += gScale * gDot + gBias * xSum;
        up_sum   += uScale * uDot + uBias * xSum;
    }

    gate_sum = simd_sum(gate_sum);
    up_sum   = simd_sum(up_sum);

    if (laneId == 0) {
        float silu_gate = gate_sum / (1.0f + exp(-gate_sum));
        intermediateOutput[r] = silu_gate * up_sum;
    }
}

/// MSL Kernel: SIMDgroup Cooperative Q4 Affine Down-Projection with Weighted Accumulation (128-bit Vectorized)
kernel void q4_down_proj_accumulate(
    device const uchar* rawDownWeight [[buffer(0)]],
    device const uchar* rawDownScales [[buffer(1)]],
    device const uchar* rawDownBiases [[buffer(2)]],
    device const float* intermediateVector [[buffer(3)]],
    device float* outputAccumulator [[buffer(4)]],
    constant uint64_t& downWeightOffset [[buffer(5)]],
    constant uint64_t& downScaleOffset [[buffer(6)]],
    constant uint64_t& downBiasOffset [[buffer(7)]],
    constant uint32_t& intermediateDim [[buffer(8)]],
    constant uint32_t& hiddenDim [[buffer(9)]],
    constant uint32_t& groupSize [[buffer(10)]],
    constant float& routingWeight [[buffer(11)]],
    uint d [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    if (d >= hiddenDim) return;

    uint32_t numGroups = intermediateDim / groupSize;
    device const uchar* dWRow = rawDownWeight + downWeightOffset + ((uint64_t)d * (intermediateDim / 8) * 4);
    device const uchar* dSRow = rawDownScales + downScaleOffset + ((uint64_t)d * numGroups * 2);
    device const uchar* dBRow = rawDownBiases + downBiasOffset + ((uint64_t)d * numGroups * 2);

    float down_sum = 0.0f;
    uint32_t numU32 = intermediateDim / 8;

    for (uint32_t i = laneId; i < numU32; i += 32) {
        uint32_t col = i * 8;
        uint32_t gIdx = col / groupSize;

        float dScale = read_bf16_unaligned(dSRow + gIdx * 2);
        float dBias  = read_bf16_unaligned(dBRow + gIdx * 2);

        uint32_t dU32 = read_u32_unaligned(dWRow + i * 4);

        float4 in4_0 = *(device const float4*)(intermediateVector + col);
        float4 in4_1 = *(device const float4*)(intermediateVector + col + 4);

        float4 dw0_3 = float4(float(dU32 & 0x0F), float((dU32 >> 4) & 0x0F), float((dU32 >> 8) & 0x0F), float((dU32 >> 12) & 0x0F));
        float4 dw4_7 = float4(float((dU32 >> 16) & 0x0F), float((dU32 >> 20) & 0x0F), float((dU32 >> 24) & 0x0F), float((dU32 >> 28) & 0x0F));

        float dDot = dot(dw0_3, in4_0) + dot(dw4_7, in4_1);
        float xSum = (in4_0.x + in4_0.y + in4_0.z + in4_0.w) + (in4_1.x + in4_1.y + in4_1.z + in4_1.w);

        down_sum += dScale * dDot + dBias * xSum;
    }

    down_sum = simd_sum(down_sum);

    if (laneId == 0) {
        outputAccumulator[d] += routingWeight * down_sum;
    }
}

/// MSL Kernel: General Q4 Affine GEMV (out = (W_q4 * in)) (128-bit Vectorized)
/// Supports 2D batched grid (outDim, batchSize, 1) with threadgroup (32, 1, 1)
kernel void q4_gemv(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const uchar* rawBiasBuffer [[buffer(2)]],
    device const float* inputVector [[buffer(3)]],
    device float* outputVector [[buffer(4)]],
    constant uint64_t& weightOffset [[buffer(5)]],
    constant uint64_t& scaleOffset [[buffer(6)]],
    constant uint64_t& biasOffset [[buffer(7)]],
    constant uint32_t& inDim [[buffer(8)]],
    constant uint32_t& outDim [[buffer(9)]],
    constant uint32_t& groupSize [[buffer(10)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint row = tgPos.x;
    uint tokenIdx = tgPos.y;
    if (row >= outDim) return;

    uint32_t numGroups = inDim / groupSize;
    device const uchar* wRow = rawWeightBuffer + weightOffset + ((uint64_t)row * (inDim / 8) * 4);
    device const uchar* sRow = rawScaleBuffer + scaleOffset + ((uint64_t)row * numGroups * 2);
    device const uchar* bRow = rawBiasBuffer + biasOffset + ((uint64_t)row * numGroups * 2);
    device const float* inPtr = inputVector + ((uint64_t)tokenIdx * inDim);

    float sum = 0.0f;
    uint32_t numU32 = inDim / 8;

    for (uint32_t i = laneId; i < numU32; i += 32) {
        uint32_t col = i * 8;
        uint32_t gIdx = col / groupSize;

        float scale = read_bf16_unaligned(sRow + gIdx * 2);
        float bias  = read_bf16_unaligned(bRow + gIdx * 2);

        uint32_t u32 = read_u32_unaligned(wRow + i * 4);

        float4 in4_0 = *(device const float4*)(inPtr + col);
        float4 in4_1 = *(device const float4*)(inPtr + col + 4);

        float4 w0_3 = float4(float(u32 & 0x0F), float((u32 >> 4) & 0x0F), float((u32 >> 8) & 0x0F), float((u32 >> 12) & 0x0F));
        float4 w4_7 = float4(float((u32 >> 16) & 0x0F), float((u32 >> 20) & 0x0F), float((u32 >> 24) & 0x0F), float((u32 >> 28) & 0x0F));

        float dotVal = dot(w0_3, in4_0) + dot(w4_7, in4_1);
        float xSum = (in4_0.x + in4_0.y + in4_0.z + in4_0.w) + (in4_1.x + in4_1.y + in4_1.z + in4_1.w);

        sum += scale * dotVal + bias * xSum;
    }

    sum = simd_sum(sum);

    if (laneId == 0) {
        outputVector[((uint64_t)tokenIdx * outDim) + row] = sum;
    }
}

/// MSL Kernel: Lookup Embedding Token Vector for Q4 Affine Quantization
kernel void lookup_embeddings_q4(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const uchar* rawBiasBuffer [[buffer(2)]],
    device float* outputVector [[buffer(3)]],
    constant uint32_t& tokenId [[buffer(4)]],
    constant uint64_t& weightOffset [[buffer(5)]],
    constant uint64_t& scaleOffset [[buffer(6)]],
    constant uint64_t& biasOffset [[buffer(7)]],
    constant uint32_t& hiddenDim [[buffer(8)]],
    constant uint32_t& groupSize [[buffer(9)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= hiddenDim) return;

    uint32_t u32Idx = id / 8;
    uint32_t shift = (id % 8) * 4;
    uint32_t gIdx = id / groupSize;
    uint32_t numGroups = hiddenDim / groupSize;

    device const uchar* wRowStart = rawWeightBuffer + weightOffset + ((uint64_t)tokenId * (hiddenDim / 8) * 4);
    device const uchar* sRowStart = rawScaleBuffer + scaleOffset + ((uint64_t)tokenId * numGroups * 2);
    device const uchar* bRowStart = rawBiasBuffer + biasOffset + ((uint64_t)tokenId * numGroups * 2);

    uint32_t packed = read_u32_unaligned(wRowStart + u32Idx * 4);
    float w4 = float((packed >> shift) & 0x0F);

    float scale = read_bf16_unaligned(sRowStart + gIdx * 2);
    float bias  = read_bf16_unaligned(bRowStart + gIdx * 2);

    outputVector[id] = scale * w4 + bias;
}

/// MSL Kernel: Q8 (8-bit affine quantized) Matrix-Vector Multiplication (y = W * x) (128-bit Vectorized)
/// Supports 2D batched grid (outDim, batchSize, 1) with threadgroup (32, 1, 1)
/// Requires 16 | groupSize (64 for every checkpoint this path serves), so a
/// 16-column chunk never straddles two affine groups.
kernel void q8_gemv(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const uchar* rawBiasBuffer [[buffer(2)]],
    device const float* inputVector [[buffer(3)]],
    device float* outputVector [[buffer(4)]],
    constant uint64_t& weightOffset [[buffer(5)]],
    constant uint64_t& scaleOffset [[buffer(6)]],
    constant uint64_t& biasOffset [[buffer(7)]],
    constant uint32_t& inDim [[buffer(8)]],
    constant uint32_t& outDim [[buffer(9)]],
    constant uint32_t& groupSize [[buffer(10)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint row = tgPos.x;
    uint tokenIdx = tgPos.y;
    if (row >= outDim) return;

    uint32_t numGroups = inDim / groupSize;
    device const uchar* wRow = rawWeightBuffer + weightOffset + ((uint64_t)row * inDim);
    device const uchar* sRow = rawScaleBuffer + scaleOffset + ((uint64_t)row * numGroups * 2);
    device const uchar* bRow = rawBiasBuffer + biasOffset + ((uint64_t)row * numGroups * 2);
    device const float* inPtr = inputVector + ((uint64_t)tokenIdx * inDim);

    float threadSum = 0.0f;
    // 16 contiguous weight bytes per lane per iteration. The previous shape gave
    // a lane 4 bytes at a 64-byte stride, so every lane sat in its own 32-byte
    // sector and one warp instruction asked the memory system for 32 sectors to
    // cover 128 bytes (4 bytes per request). Contiguous 16-byte chunks put two
    // lanes in a sector and cover 512 bytes with 16 requests (32 bytes per
    // request), and each chunk still lies inside one affine group because 16
    // divides groupSize for every checkpoint this path serves (64).
    //
    // The chunk loop is GATED on that division rather than assuming it: a group
    // size that does not divide 16 would let one chunk straddle two groups and
    // apply one group's scale to the other's values, so such a call runs the
    // scalar tail instead (correct, and only slower).
    //
    // ALIGNMENT: `wRow + colStart` is read as `uchar4`, which Apple GPUs require
    // to be 4-byte aligned, and `inPtr + colStart` as `float4` (16-byte). A row
    // starts at `weightOffset + row * inDim`, so the producer must keep every
    // tensor's offset 16-byte aligned and `inDim` a multiple of 16. The dense
    // repack does both (`DenseRepacker.tensorAlignment`) and both loaders refuse
    // a manifest that does not (`dense_weights.json`'s `blob_size` and alignment
    // checks); a misaligned row reads garbage rather than the checkpoint's bytes.
    uint32_t numChunks16 = (groupSize % 16 == 0) ? (inDim / 16) : 0;
    for (uint32_t c = laneId; c < numChunks16; c += 32) {
        uint32_t colStart = c * 16;
        uint32_t g = min(colStart / groupSize, numGroups > 0 ? numGroups - 1 : 0);
        float scale = read_bf16_unaligned(sRow + g * 2);
        float bias  = read_bf16_unaligned(bRow + g * 2);

        uchar4 w0 = *(device const uchar4*)(wRow + colStart);
        uchar4 w1 = *(device const uchar4*)(wRow + colStart + 4);
        uchar4 w2 = *(device const uchar4*)(wRow + colStart + 8);
        uchar4 w3 = *(device const uchar4*)(wRow + colStart + 12);
        device const float4* inVec4 = (device const float4*)(inPtr + colStart);
        float4 x0 = inVec4[0];
        float4 x1 = inVec4[1];
        float4 x2 = inVec4[2];
        float4 x3 = inVec4[3];

        float4 f0 = float4(float(w0.x), float(w0.y), float(w0.z), float(w0.w));
        float4 f1 = float4(float(w1.x), float(w1.y), float(w1.z), float(w1.w));
        float4 f2 = float4(float(w2.x), float(w2.y), float(w2.z), float(w2.w));
        float4 f3 = float4(float(w3.x), float(w3.y), float(w3.z), float(w3.w));

        float groupSum = dot(f0, x0);
        groupSum += dot(f1, x1);
        groupSum += dot(f2, x2);
        groupSum += dot(f3, x3);

        float groupXSum = (x0.x + x0.y + x0.z + x0.w)
                        + (x1.x + x1.y + x1.z + x1.w)
                        + (x2.x + x2.y + x2.z + x2.w)
                        + (x3.x + x3.y + x3.z + x3.w);

        threadSum += scale * groupSum + bias * groupXSum;
    }
    // Columns past the last whole 16-byte chunk (none for the widths this path
    // serves) keep the scalar tail so a short row cannot overrun the buffer. The
    // group index is CLAMPED, here and in the chunk loop above: a row whose width
    // is not a multiple of `groupSize` would otherwise index the row's scale
    // companion past its end and read the next row's scales.
    for (uint32_t col = numChunks16 * 16 + laneId; col < inDim; col += 32) {
        uint32_t g = min(col / groupSize, numGroups > 0 ? numGroups - 1 : 0);
        float scale = read_bf16_unaligned(sRow + g * 2);
        float bias  = read_bf16_unaligned(bRow + g * 2);
        float x = inPtr[col];
        threadSum += scale * (float(wRow[col]) * x) + bias * x;
    }

    float totalSum = simd_sum(threadSum);
    if (laneId == 0) {
        outputVector[((uint64_t)tokenIdx * outDim) + row] = totalSum;
    }
}

/// MSL Kernel: Lookup Embedding Token Vector for Q8 Affine Quantization
kernel void lookup_embeddings_q8(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const uchar* rawBiasBuffer [[buffer(2)]],
    device float* outputVector [[buffer(3)]],
    constant uint32_t& tokenId [[buffer(4)]],
    constant uint64_t& weightOffset [[buffer(5)]],
    constant uint64_t& scaleOffset [[buffer(6)]],
    constant uint64_t& biasOffset [[buffer(7)]],
    constant uint32_t& hiddenDim [[buffer(8)]],
    constant uint32_t& groupSize [[buffer(9)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= hiddenDim) return;

    uint32_t gIdx = id / groupSize;
    uint32_t numGroups = hiddenDim / groupSize;

    device const uchar* wRowStart = rawWeightBuffer + weightOffset + ((uint64_t)tokenId * hiddenDim);
    device const uchar* sRowStart = rawScaleBuffer + scaleOffset + ((uint64_t)tokenId * numGroups * 2);
    device const uchar* bRowStart = rawBiasBuffer + biasOffset + ((uint64_t)tokenId * numGroups * 2);

    float w8 = float(wRowStart[id]);
    float scale = read_bf16_unaligned(sRowStart + gIdx * 2);
    float bias  = read_bf16_unaligned(bRowStart + gIdx * 2);

    outputVector[id] = scale * w8 + bias;
}

/// MSL Kernel: SIMDgroup Cooperative Q8 Affine SwiGLU Gate & Up Projections (128-bit Vectorized)
kernel void q8_swiglu_gate_up(
    device const uchar* rawGateWeight [[buffer(0)]],
    device const uchar* rawGateScales [[buffer(1)]],
    device const uchar* rawGateBiases [[buffer(2)]],
    device const uchar* rawUpWeight [[buffer(3)]],
    device const uchar* rawUpScales [[buffer(4)]],
    device const uchar* rawUpBiases [[buffer(5)]],
    device const float* inputVector [[buffer(6)]],
    device float* intermediateOutput [[buffer(7)]],
    constant uint64_t& gateWeightOffset [[buffer(8)]],
    constant uint64_t& gateScaleOffset [[buffer(9)]],
    constant uint64_t& gateBiasOffset [[buffer(10)]],
    constant uint64_t& upWeightOffset [[buffer(11)]],
    constant uint64_t& upScaleOffset [[buffer(12)]],
    constant uint64_t& upBiasOffset [[buffer(13)]],
    constant uint32_t& hiddenDim [[buffer(14)]],
    constant uint32_t& intermediateDim [[buffer(15)]],
    constant uint32_t& groupSize [[buffer(16)]],
    uint r [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    if (r >= intermediateDim) return;

    uint32_t numGroups = hiddenDim / groupSize;
    device const uchar* gWRow = rawGateWeight + gateWeightOffset + ((uint64_t)r * hiddenDim);
    device const uchar* gSRow = rawGateScales + gateScaleOffset + ((uint64_t)r * numGroups * 2);
    device const uchar* gBRow = rawGateBiases + gateBiasOffset + ((uint64_t)r * numGroups * 2);

    device const uchar* uWRow = rawUpWeight + upWeightOffset + ((uint64_t)r * hiddenDim);
    device const uchar* uSRow = rawUpScales + upScaleOffset + ((uint64_t)r * numGroups * 2);
    device const uchar* uBRow = rawUpBiases + upBiasOffset + ((uint64_t)r * numGroups * 2);

    float gate_sum = 0.0f;
    float up_sum   = 0.0f;

    // 16 contiguous bytes per lane per projection per iteration — see the note in
    // `q8_gemv`: a 4-byte lane stride spends one memory request per 4 bytes,
    // while a 16-byte chunk keeps two lanes in one sector and fills it.
    uint32_t numChunks16 = (groupSize % 16 == 0) ? (hiddenDim / 16) : 0;
    for (uint32_t c = laneId; c < numChunks16; c += 32) {
        uint32_t colStart = c * 16;
        uint32_t g = min(colStart / groupSize, numGroups > 0 ? numGroups - 1 : 0);
        float gScale = read_bf16_unaligned(gSRow + g * 2);
        float gBias  = read_bf16_unaligned(gBRow + g * 2);
        float uScale = read_bf16_unaligned(uSRow + g * 2);
        float uBias  = read_bf16_unaligned(uBRow + g * 2);

        uchar4 gw0 = *(device const uchar4*)(gWRow + colStart);
        uchar4 gw1 = *(device const uchar4*)(gWRow + colStart + 4);
        uchar4 gw2 = *(device const uchar4*)(gWRow + colStart + 8);
        uchar4 gw3 = *(device const uchar4*)(gWRow + colStart + 12);
        uchar4 uw0 = *(device const uchar4*)(uWRow + colStart);
        uchar4 uw1 = *(device const uchar4*)(uWRow + colStart + 4);
        uchar4 uw2 = *(device const uchar4*)(uWRow + colStart + 8);
        uchar4 uw3 = *(device const uchar4*)(uWRow + colStart + 12);

        device const float4* inVec4 = (device const float4*)(inputVector + colStart);
        float4 x0 = inVec4[0];
        float4 x1 = inVec4[1];
        float4 x2 = inVec4[2];
        float4 x3 = inVec4[3];

        float4 g0 = float4(float(gw0.x), float(gw0.y), float(gw0.z), float(gw0.w));
        float4 g1 = float4(float(gw1.x), float(gw1.y), float(gw1.z), float(gw1.w));
        float4 g2 = float4(float(gw2.x), float(gw2.y), float(gw2.z), float(gw2.w));
        float4 g3 = float4(float(gw3.x), float(gw3.y), float(gw3.z), float(gw3.w));
        float4 u0 = float4(float(uw0.x), float(uw0.y), float(uw0.z), float(uw0.w));
        float4 u1 = float4(float(uw1.x), float(uw1.y), float(uw1.z), float(uw1.w));
        float4 u2 = float4(float(uw2.x), float(uw2.y), float(uw2.z), float(uw2.w));
        float4 u3 = float4(float(uw3.x), float(uw3.y), float(uw3.z), float(uw3.w));

        float gGroupSum = dot(g0, x0);
        gGroupSum += dot(g1, x1);
        gGroupSum += dot(g2, x2);
        gGroupSum += dot(g3, x3);

        float uGroupSum = dot(u0, x0);
        uGroupSum += dot(u1, x1);
        uGroupSum += dot(u2, x2);
        uGroupSum += dot(u3, x3);

        float groupXSum = (x0.x + x0.y + x0.z + x0.w)
                        + (x1.x + x1.y + x1.z + x1.w)
                        + (x2.x + x2.y + x2.z + x2.w)
                        + (x3.x + x3.y + x3.z + x3.w);

        gate_sum += gScale * gGroupSum + gBias * groupXSum;
        up_sum   += uScale * uGroupSum + uBias * groupXSum;
    }
    for (uint32_t col = numChunks16 * 16 + laneId; col < hiddenDim; col += 32) {
        uint32_t g = min(col / groupSize, numGroups > 0 ? numGroups - 1 : 0);
        float gScale = read_bf16_unaligned(gSRow + g * 2);
        float gBias  = read_bf16_unaligned(gBRow + g * 2);
        float uScale = read_bf16_unaligned(uSRow + g * 2);
        float uBias  = read_bf16_unaligned(uBRow + g * 2);
        float x = inputVector[col];
        gate_sum += gScale * (float(gWRow[col]) * x) + gBias * x;
        up_sum   += uScale * (float(uWRow[col]) * x) + uBias * x;
    }

    gate_sum = simd_sum(gate_sum);
    up_sum   = simd_sum(up_sum);

    if (laneId == 0) {
        float silu_gate = gate_sum / (1.0f + exp(-gate_sum));
        intermediateOutput[r] = silu_gate * up_sum;
    }
}

/// MSL Kernel: SIMDgroup Cooperative Mixed Q4-Gate / Q8-Up Affine SwiGLU Projections
kernel void q4_gate_q8_up_swiglu(
    device const uchar* rawGateWeight [[buffer(0)]],
    device const uchar* rawGateScales [[buffer(1)]],
    device const uchar* rawGateBiases [[buffer(2)]],
    device const uchar* rawUpWeight [[buffer(3)]],
    device const uchar* rawUpScales [[buffer(4)]],
    device const uchar* rawUpBiases [[buffer(5)]],
    device const float* inputVector [[buffer(6)]],
    device float* intermediateOutput [[buffer(7)]],
    constant uint64_t& gateWeightOffset [[buffer(8)]],
    constant uint64_t& gateScaleOffset [[buffer(9)]],
    constant uint64_t& gateBiasOffset [[buffer(10)]],
    constant uint64_t& upWeightOffset [[buffer(11)]],
    constant uint64_t& upScaleOffset [[buffer(12)]],
    constant uint64_t& upBiasOffset [[buffer(13)]],
    constant uint32_t& hiddenDim [[buffer(14)]],
    constant uint32_t& intermediateDim [[buffer(15)]],
    constant uint32_t& groupSize [[buffer(16)]],
    uint r [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    if (r >= intermediateDim) return;

    uint32_t numGroups = hiddenDim / groupSize;
    device const uchar* gWRow = rawGateWeight + gateWeightOffset + ((uint64_t)r * (hiddenDim / 8) * 4);
    device const uchar* gSRow = rawGateScales + gateScaleOffset + ((uint64_t)r * numGroups * 2);
    device const uchar* gBRow = rawGateBiases + gateBiasOffset + ((uint64_t)r * numGroups * 2);

    device const uchar* uWRow = rawUpWeight + upWeightOffset + ((uint64_t)r * hiddenDim);
    device const uchar* uSRow = rawUpScales + upScaleOffset + ((uint64_t)r * numGroups * 2);
    device const uchar* uBRow = rawUpBiases + upBiasOffset + ((uint64_t)r * numGroups * 2);

    float gate_sum = 0.0f;
    float up_sum   = 0.0f;

    uint32_t numU32 = hiddenDim / 8;
    for (uint32_t i = laneId; i < numU32; i += 32) {
        uint32_t col = i * 8;
        uint32_t gIdx = col / groupSize;

        float gScale = read_bf16_unaligned(gSRow + gIdx * 2);
        float gBias  = read_bf16_unaligned(gBRow + gIdx * 2);
        float uScale = read_bf16_unaligned(uSRow + gIdx * 2);
        float uBias  = read_bf16_unaligned(uBRow + gIdx * 2);

        uint32_t gU32 = read_u32_unaligned(gWRow + i * 4);

        float4 in4_0 = *(device const float4*)(inputVector + col);
        float4 in4_1 = *(device const float4*)(inputVector + col + 4);

        float4 gw0_3 = float4(float(gU32 & 0x0F), float((gU32 >> 4) & 0x0F), float((gU32 >> 8) & 0x0F), float((gU32 >> 12) & 0x0F));
        float4 gw4_7 = float4(float((gU32 >> 16) & 0x0F), float((gU32 >> 20) & 0x0F), float((gU32 >> 24) & 0x0F), float((gU32 >> 28) & 0x0F));

        float4 uw0_3 = float4(float(uWRow[col + 0]), float(uWRow[col + 1]), float(uWRow[col + 2]), float(uWRow[col + 3]));
        float4 uw4_7 = float4(float(uWRow[col + 4]), float(uWRow[col + 5]), float(uWRow[col + 6]), float(uWRow[col + 7]));

        float gDot = dot(gw0_3, in4_0) + dot(gw4_7, in4_1);
        float uDot = dot(uw0_3, in4_0) + dot(uw4_7, in4_1);
        float xSum = (in4_0.x + in4_0.y + in4_0.z + in4_0.w) + (in4_1.x + in4_1.y + in4_1.z + in4_1.w);

        gate_sum += gScale * gDot + gBias * xSum;
        up_sum   += uScale * uDot + uBias * xSum;
    }

    gate_sum = simd_sum(gate_sum);
    up_sum   = simd_sum(up_sum);

    if (laneId == 0) {
        float silu_gate = gate_sum / (1.0f + exp(-gate_sum));
        intermediateOutput[r] = silu_gate * up_sum;
    }
}

/// MSL Kernel: SIMDgroup Cooperative Mixed Q8-Gate / Q4-Up Affine SwiGLU Projections
kernel void q8_gate_q4_up_swiglu(
    device const uchar* rawGateWeight [[buffer(0)]],
    device const uchar* rawGateScales [[buffer(1)]],
    device const uchar* rawGateBiases [[buffer(2)]],
    device const uchar* rawUpWeight [[buffer(3)]],
    device const uchar* rawUpScales [[buffer(4)]],
    device const uchar* rawUpBiases [[buffer(5)]],
    device const float* inputVector [[buffer(6)]],
    device float* intermediateOutput [[buffer(7)]],
    constant uint64_t& gateWeightOffset [[buffer(8)]],
    constant uint64_t& gateScaleOffset [[buffer(9)]],
    constant uint64_t& gateBiasOffset [[buffer(10)]],
    constant uint64_t& upWeightOffset [[buffer(11)]],
    constant uint64_t& upScaleOffset [[buffer(12)]],
    constant uint64_t& upBiasOffset [[buffer(13)]],
    constant uint32_t& hiddenDim [[buffer(14)]],
    constant uint32_t& intermediateDim [[buffer(15)]],
    constant uint32_t& groupSize [[buffer(16)]],
    uint r [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    if (r >= intermediateDim) return;

    uint32_t numGroups = hiddenDim / groupSize;
    device const uchar* gWRow = rawGateWeight + gateWeightOffset + ((uint64_t)r * hiddenDim);
    device const uchar* gSRow = rawGateScales + gateScaleOffset + ((uint64_t)r * numGroups * 2);
    device const uchar* gBRow = rawGateBiases + gateBiasOffset + ((uint64_t)r * numGroups * 2);

    device const uchar* uWRow = rawUpWeight + upWeightOffset + ((uint64_t)r * (hiddenDim / 8) * 4);
    device const uchar* uSRow = rawUpScales + upScaleOffset + ((uint64_t)r * numGroups * 2);
    device const uchar* uBRow = rawUpBiases + upBiasOffset + ((uint64_t)r * numGroups * 2);

    float gate_sum = 0.0f;
    float up_sum   = 0.0f;

    uint32_t numU32 = hiddenDim / 8;
    for (uint32_t i = laneId; i < numU32; i += 32) {
        uint32_t col = i * 8;
        uint32_t gIdx = col / groupSize;

        float gScale = read_bf16_unaligned(gSRow + gIdx * 2);
        float gBias  = read_bf16_unaligned(gBRow + gIdx * 2);
        float uScale = read_bf16_unaligned(uSRow + gIdx * 2);
        float uBias  = read_bf16_unaligned(uBRow + gIdx * 2);

        uint32_t uU32 = read_u32_unaligned(uWRow + i * 4);

        float4 in4_0 = *(device const float4*)(inputVector + col);
        float4 in4_1 = *(device const float4*)(inputVector + col + 4);

        float4 gw0_3 = float4(float(gWRow[col + 0]), float(gWRow[col + 1]), float(gWRow[col + 2]), float(gWRow[col + 3]));
        float4 gw4_7 = float4(float(gWRow[col + 4]), float(gWRow[col + 5]), float(gWRow[col + 6]), float(gWRow[col + 7]));

        float4 uw0_3 = float4(float(uU32 & 0x0F), float((uU32 >> 4) & 0x0F), float((uU32 >> 8) & 0x0F), float((uU32 >> 12) & 0x0F));
        float4 uw4_7 = float4(float((uU32 >> 16) & 0x0F), float((uU32 >> 20) & 0x0F), float((uU32 >> 24) & 0x0F), float((uU32 >> 28) & 0x0F));

        float gDot = dot(gw0_3, in4_0) + dot(gw4_7, in4_1);
        float uDot = dot(uw0_3, in4_0) + dot(uw4_7, in4_1);
        float xSum = (in4_0.x + in4_0.y + in4_0.z + in4_0.w) + (in4_1.x + in4_1.y + in4_1.z + in4_1.w);

        gate_sum += gScale * gDot + gBias * xSum;
        up_sum   += uScale * uDot + uBias * xSum;
    }

    gate_sum = simd_sum(gate_sum);
    up_sum   = simd_sum(up_sum);

    if (laneId == 0) {
        float silu_gate = gate_sum / (1.0f + exp(-gate_sum));
        intermediateOutput[r] = silu_gate * up_sum;
    }
}

/// MSL Kernel: SIMDgroup Cooperative Q8 Affine Down-Projection with Weighted Accumulation (128-bit Vectorized)
kernel void q8_down_proj_accumulate(
    device const uchar* rawDownWeight [[buffer(0)]],
    device const uchar* rawDownScales [[buffer(1)]],
    device const uchar* rawDownBiases [[buffer(2)]],
    device const float* intermediateVector [[buffer(3)]],
    device float* outputAccumulator [[buffer(4)]],
    constant uint64_t& downWeightOffset [[buffer(5)]],
    constant uint64_t& downScaleOffset [[buffer(6)]],
    constant uint64_t& downBiasOffset [[buffer(7)]],
    constant uint32_t& intermediateDim [[buffer(8)]],
    constant uint32_t& hiddenDim [[buffer(9)]],
    constant uint32_t& groupSize [[buffer(10)]],
    constant float& routingWeight [[buffer(11)]],
    uint d [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    if (d >= hiddenDim) return;

    uint32_t numGroups = intermediateDim / groupSize;
    device const uchar* dWRow = rawDownWeight + downWeightOffset + ((uint64_t)d * intermediateDim);
    device const uchar* dSRow = rawDownScales + downScaleOffset + ((uint64_t)d * numGroups * 2);
    device const uchar* dBRow = rawDownBiases + downBiasOffset + ((uint64_t)d * numGroups * 2);

    float down_sum = 0.0f;

    // 16 contiguous weight bytes per lane per iteration — see `q8_gemv`.
    uint32_t numChunks16 = (groupSize % 16 == 0) ? (intermediateDim / 16) : 0;
    for (uint32_t c = laneId; c < numChunks16; c += 32) {
        uint32_t colStart = c * 16;
        uint32_t g = min(colStart / groupSize, numGroups > 0 ? numGroups - 1 : 0);
        float dScale = read_bf16_unaligned(dSRow + g * 2);
        float dBias  = read_bf16_unaligned(dBRow + g * 2);

        uchar4 w0 = *(device const uchar4*)(dWRow + colStart);
        uchar4 w1 = *(device const uchar4*)(dWRow + colStart + 4);
        uchar4 w2 = *(device const uchar4*)(dWRow + colStart + 8);
        uchar4 w3 = *(device const uchar4*)(dWRow + colStart + 12);

        device const float4* inVec4 = (device const float4*)(intermediateVector + colStart);
        float4 x0 = inVec4[0];
        float4 x1 = inVec4[1];
        float4 x2 = inVec4[2];
        float4 x3 = inVec4[3];

        float4 f0 = float4(float(w0.x), float(w0.y), float(w0.z), float(w0.w));
        float4 f1 = float4(float(w1.x), float(w1.y), float(w1.z), float(w1.w));
        float4 f2 = float4(float(w2.x), float(w2.y), float(w2.z), float(w2.w));
        float4 f3 = float4(float(w3.x), float(w3.y), float(w3.z), float(w3.w));

        float dGroupSum = dot(f0, x0);
        dGroupSum += dot(f1, x1);
        dGroupSum += dot(f2, x2);
        dGroupSum += dot(f3, x3);

        float groupXSum = (x0.x + x0.y + x0.z + x0.w)
                        + (x1.x + x1.y + x1.z + x1.w)
                        + (x2.x + x2.y + x2.z + x2.w)
                        + (x3.x + x3.y + x3.z + x3.w);

        down_sum += dScale * dGroupSum + dBias * groupXSum;
    }
    for (uint32_t col = numChunks16 * 16 + laneId; col < intermediateDim; col += 32) {
        uint32_t g = min(col / groupSize, numGroups > 0 ? numGroups - 1 : 0);
        float dScale = read_bf16_unaligned(dSRow + g * 2);
        float dBias  = read_bf16_unaligned(dBRow + g * 2);
        float x = intermediateVector[col];
        down_sum += dScale * (float(dWRow[col]) * x) + dBias * x;
    }

    down_sum = simd_sum(down_sum);

    if (laneId == 0) {
        outputAccumulator[d] += routingWeight * down_sum;
    }
}

/// MSL Kernel: 32-Thread SIMDgroup Cooperative MXFP8 GEMV (out = W * x) (128-bit Vectorized)
/// Supports 2D batched grid (outDim, batchSize, 1) with threadgroup (32, 1, 1)
kernel void mxfp8_gemv_simd(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const float* inputVector [[buffer(1)]],
    device float* outputVector [[buffer(2)]],
    device const uchar* rawScaleBuffer [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint row = tgPos.x;
    uint tokenIdx = tgPos.y;
    if (row >= outDim) return;

    uint32_t blocksPerRow = inDim / 32;
    uint64_t rowWeightStart = weightOffset + ((uint64_t)row * inDim);
    uint64_t rowScaleStart  = scaleOffset  + ((uint64_t)row * blocksPerRow);
    device const float* inPtr = inputVector + ((uint64_t)tokenIdx * inDim);

    float threadDot = 0.0f;

    for (uint32_t b = laneId; b < blocksPerRow; b += 32) {
        uint8_t scaleByte = rawScaleBuffer[rowScaleStart + b];
        int scaleExp = (int)scaleByte - 127;
        float scale = exp2((float)scaleExp);

        uint64_t blkStart = rowWeightStart + ((uint64_t)b * 32);
        uint32_t inStart = b * 32;

        device const uchar4* w4 = (device const uchar4*)(rawWeightBuffer + blkStart);
        device const float4* in4 = (device const float4*)(inPtr + inStart);

        for (uint32_t i = 0; i < 8; i++) {
            uchar4 bytes = w4[i];
            float4 x = in4[i];
            float4 w = float4(unpack_e4m3(bytes.x), unpack_e4m3(bytes.y), unpack_e4m3(bytes.z), unpack_e4m3(bytes.w)) * scale;
            threadDot += dot(w, x);
        }
    }

    float totalDot = simd_sum(threadDot);
    if (laneId == 0) {
        outputVector[((uint64_t)tokenIdx * outDim) + row] = totalDot;
    }
}

/// MSL Kernel: 32-Thread SIMDgroup Cooperative MXFP8 SwiGLU Gate & Up Projections (128-bit Vectorized)
kernel void mxfp8_swiglu_gate_up_simd(
    device const uchar* gateWeightBuffer [[buffer(0)]],
    device const uchar* upWeightBuffer [[buffer(1)]],
    device const float* inputVector [[buffer(2)]],
    device float* intermediateState [[buffer(3)]],
    device const uchar* gateScaleBuffer [[buffer(4)]],
    device const uchar* upScaleBuffer [[buffer(5)]],
    constant uint64_t& gateWeightOffset [[buffer(6)]],
    constant uint64_t& gateScaleOffset [[buffer(7)]],
    constant uint64_t& upWeightOffset [[buffer(8)]],
    constant uint64_t& upScaleOffset [[buffer(9)]],
    constant uint32_t& inDim [[buffer(10)]],
    constant uint32_t& intermediateDim [[buffer(11)]],
    uint d [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    if (d >= intermediateDim) return;

    uint32_t blocksPerRow = inDim / 32;
    uint64_t gRowStart = gateWeightOffset + ((uint64_t)d * inDim);
    uint64_t gScaleStart = gateScaleOffset + ((uint64_t)d * blocksPerRow);
    uint64_t uRowStart = upWeightOffset + ((uint64_t)d * inDim);
    uint64_t uScaleStart = upScaleOffset + ((uint64_t)d * blocksPerRow);

    float gate_dot = 0.0f;
    float up_dot = 0.0f;

    for (uint32_t b = laneId; b < blocksPerRow; b += 32) {
        uint8_t gScaleByte = gateScaleBuffer[gScaleStart + b];
        float gScale = exp2((float)((int)gScaleByte - 127));

        uint8_t uScaleByte = upScaleBuffer[uScaleStart + b];
        float uScale = exp2((float)((int)uScaleByte - 127));

        uint64_t gBlk = gRowStart + ((uint64_t)b * 32);
        uint64_t uBlk = uRowStart + ((uint64_t)b * 32);
        uint32_t inStart = b * 32;

        device const uchar4* gw4 = (device const uchar4*)(gateWeightBuffer + gBlk);
        device const uchar4* uw4 = (device const uchar4*)(upWeightBuffer + uBlk);
        device const float4* in4 = (device const float4*)(inputVector + inStart);

        for (uint32_t i = 0; i < 8; i++) {
            uchar4 gBytes = gw4[i];
            uchar4 uBytes = uw4[i];
            float4 x = in4[i];

            float4 gw = float4(unpack_e4m3(gBytes.x), unpack_e4m3(gBytes.y), unpack_e4m3(gBytes.z), unpack_e4m3(gBytes.w)) * gScale;
            float4 uw = float4(unpack_e4m3(uBytes.x), unpack_e4m3(uBytes.y), unpack_e4m3(uBytes.z), unpack_e4m3(uBytes.w)) * uScale;

            gate_dot += dot(gw, x);
            up_dot += dot(uw, x);
        }
    }

    gate_dot = simd_sum(gate_dot);
    up_dot = simd_sum(up_dot);

    if (laneId == 0) {
        float silu_gate = gate_dot / (1.0f + exp(-gate_dot));
        intermediateState[d] = silu_gate * up_dot;
    }
}

/// MSL Kernel: 32-Thread SIMDgroup Cooperative MXFP8 Down-Projection with Weighted Accumulation (128-bit Vectorized)
kernel void mxfp8_down_proj_accumulate_simd(
    device const uchar* downWeightBuffer [[buffer(0)]],
    device const float* intermediateState [[buffer(1)]],
    device float* outputAccumulator [[buffer(2)]],
    device const uchar* downScaleBuffer [[buffer(3)]],
    constant uint64_t& downWeightOffset [[buffer(4)]],
    constant uint64_t& downScaleOffset [[buffer(5)]],
    constant uint32_t& intermediateDim [[buffer(6)]],
    constant uint32_t& inDim [[buffer(7)]],
    constant float& routingWeight [[buffer(8)]],
    uint d [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    if (d >= inDim) return;

    uint32_t blocksPerRow = intermediateDim / 32;
    uint64_t dRowStart = downWeightOffset + ((uint64_t)d * intermediateDim);
    uint64_t dScaleStart = downScaleOffset + ((uint64_t)d * blocksPerRow);

    float down_dot = 0.0f;

    for (uint32_t b = laneId; b < blocksPerRow; b += 32) {
        uint8_t dScaleByte = downScaleBuffer[dScaleStart + b];
        float dScale = exp2((float)((int)dScaleByte - 127));

        uint64_t dBlk = dRowStart + ((uint64_t)b * 32);
        uint32_t interStart = b * 32;

        device const uchar4* dw4 = (device const uchar4*)(downWeightBuffer + dBlk);
        device const float4* in4 = (device const float4*)(intermediateState + interStart);

        for (uint32_t i = 0; i < 8; i++) {
            uchar4 dBytes = dw4[i];
            float4 x = in4[i];
            float4 dw = float4(unpack_e4m3(dBytes.x), unpack_e4m3(dBytes.y), unpack_e4m3(dBytes.z), unpack_e4m3(dBytes.w)) * dScale;
            down_dot += dot(dw, x);
        }
    }

    down_dot = simd_sum(down_dot);

    if (laneId == 0) {
        outputAccumulator[d] += routingWeight * down_dot;
    }
}

// ============================================================================
// Qwen 3.8 Flash Next Specialized MSL Kernels
// ============================================================================

/// MSL Kernel: 512-Expert Top-K MoE Router (BF16)
/// Computes 512 expert gating logits, selects top-K (e.g. top-10) expert IDs, and computes normalized Softmax.
kernel void moe_router_topk_512_bf16(
    device const ushort* rawBaseBuffer [[buffer(0)]],
    device const float* inputHiddenState [[buffer(1)]],
    device uint32_t* outExpertIndices [[buffer(2)]],
    device float* outRoutingWeights [[buffer(3)]],
    constant uint64_t& gateWeightOffset [[buffer(4)]],
    constant uint32_t& hiddenDim [[buffer(5)]],
    constant uint32_t& numExperts [[buffer(6)]],     // 512
    constant uint32_t& topK [[buffer(7)]],           // 10
    uint tid [[thread_position_in_threadgroup]],
    uint tokenIdx [[threadgroup_position_in_grid]]
) {
    threadgroup float sharedLogits[512];

    // Compute dot products for all experts (each of 256 threads processes 2 experts)
    uint32_t exp0 = tid * 2;
    uint32_t exp1 = tid * 2 + 1;
    uint64_t baseUshortOffset = gateWeightOffset / 2;
    device const float* tokenH = inputHiddenState + (tokenIdx * hiddenDim);
    uint32_t num4 = hiddenDim / 4;

    if (exp0 < numExperts && exp0 < 512) {
        uint64_t rowOffset0 = baseUshortOffset + ((uint64_t)exp0 * (uint64_t)hiddenDim);
        device const ushort* wRow0 = rawBaseBuffer + rowOffset0;
        float sum0 = 0.0f;
        for (uint32_t i = 0; i < num4; i++) {
            uint32_t d = i * 4;
            sum0 += bf16_to_fp32(wRow0[d + 0]) * tokenH[d + 0];
            sum0 += bf16_to_fp32(wRow0[d + 1]) * tokenH[d + 1];
            sum0 += bf16_to_fp32(wRow0[d + 2]) * tokenH[d + 2];
            sum0 += bf16_to_fp32(wRow0[d + 3]) * tokenH[d + 3];
        }
        sharedLogits[exp0] = sum0;
    }

    if (exp1 < numExperts && exp1 < 512) {
        uint64_t rowOffset1 = baseUshortOffset + ((uint64_t)exp1 * (uint64_t)hiddenDim);
        device const ushort* wRow1 = rawBaseBuffer + rowOffset1;
        float sum1 = 0.0f;
        for (uint32_t i = 0; i < num4; i++) {
            uint32_t d = i * 4;
            sum1 += bf16_to_fp32(wRow1[d + 0]) * tokenH[d + 0];
            sum1 += bf16_to_fp32(wRow1[d + 1]) * tokenH[d + 1];
            sum1 += bf16_to_fp32(wRow1[d + 2]) * tokenH[d + 2];
            sum1 += bf16_to_fp32(wRow1[d + 3]) * tokenH[d + 3];
        }
        sharedLogits[exp1] = sum1;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread 0 performs Top-K selection and normalized Softmax
    if (tid == 0) {
        uint32_t topIndices[16];
        float topValues[16];
        uint32_t k = min(topK, (uint32_t)16);

        for (uint32_t i = 0; i < k; i++) {
            topValues[i] = -INFINITY;
            topIndices[i] = 0;
        }

        uint32_t validExperts = min(numExperts, (uint32_t)512);
        for (uint32_t e = 0; e < validExperts; e++) {
            float val = sharedLogits[e];
            if (val > topValues[k - 1]) {
                int insertPos = (int)k - 1;
                while (insertPos > 0 && val > topValues[insertPos - 1]) {
                    topValues[insertPos] = topValues[insertPos - 1];
                    topIndices[insertPos] = topIndices[insertPos - 1];
                    insertPos--;
                }
                topValues[insertPos] = val;
                topIndices[insertPos] = e;
            }
        }

        float maxVal = topValues[0];
        float sumExp = 0.0f;
        float exps[16];
        for (uint32_t i = 0; i < k; i++) {
            exps[i] = exp(topValues[i] - maxVal);
            sumExp += exps[i];
        }

        float invSum = (sumExp > 0.0f) ? (1.0f / sumExp) : 0.0f;

        device uint32_t* tokenOutIndices = outExpertIndices + (tokenIdx * topK);
        device float* tokenOutWeights = outRoutingWeights + (tokenIdx * topK);

        for (uint32_t i = 0; i < k; i++) {
            tokenOutIndices[i] = topIndices[i];
            tokenOutWeights[i] = exps[i] * invSum;
        }
    }
}

/// MSL Kernel: 512-Expert Top-K MoE Router (Q4 Quantized Weights)
kernel void moe_router_topk_512_q4(
    device const uchar* rawBaseBuffer [[buffer(0)]],
    device const float* inputHiddenState [[buffer(1)]],
    device uint32_t* outExpertIndices [[buffer(2)]],
    device float* outRoutingWeights [[buffer(3)]],
    constant uint64_t& gateWeightOffset [[buffer(4)]],
    constant uint32_t& hiddenDim [[buffer(5)]],
    constant uint32_t& numExperts [[buffer(6)]],     // 512
    constant uint32_t& topK [[buffer(7)]],           // 10
    uint tid [[thread_position_in_threadgroup]],
    uint tokenIdx [[threadgroup_position_in_grid]]
) {
    threadgroup float sharedLogits[512];

    uint32_t exp0 = tid * 2;
    uint32_t exp1 = tid * 2 + 1;
    device const float* tokenH = inputHiddenState + (tokenIdx * hiddenDim);
    uint32_t blocksPerRow = hiddenDim / 32;
    uint64_t bytesPerRow = blocksPerRow * 18; // 16 bytes weights + 2 bytes scale per 32-block

    if (exp0 < numExperts && exp0 < 512) {
        uint64_t rowOffset0 = gateWeightOffset + ((uint64_t)exp0 * bytesPerRow);
        device const uchar* rowPtr0 = rawBaseBuffer + rowOffset0;
        float sum0 = 0.0f;
        for (uint32_t b = 0; b < blocksPerRow; b++) {
            device const uchar* blk = rowPtr0 + (b * 18);
            ushort scaleU16 = (ushort)blk[0] | ((ushort)blk[1] << 8);
            float scale = (float)as_type<half>(scaleU16);
            device const uchar* nibbles = blk + 2;
            uint32_t hBase = b * 32;

            for (uint32_t i = 0; i < 16; i++) {
                uchar byteVal = nibbles[i];
                float w0 = ((float)(int)(byteVal & 0x0F) - 8.0f) * scale;
                float w1 = ((float)(int)(byteVal >> 4) - 8.0f) * scale;
                sum0 += w0 * tokenH[hBase + i * 2];
                sum0 += w1 * tokenH[hBase + i * 2 + 1];
            }
        }
        sharedLogits[exp0] = sum0;
    }

    if (exp1 < numExperts && exp1 < 512) {
        uint64_t rowOffset1 = gateWeightOffset + ((uint64_t)exp1 * bytesPerRow);
        device const uchar* rowPtr1 = rawBaseBuffer + rowOffset1;
        float sum1 = 0.0f;
        for (uint32_t b = 0; b < blocksPerRow; b++) {
            device const uchar* blk = rowPtr1 + (b * 18);
            ushort scaleU16 = (ushort)blk[0] | ((ushort)blk[1] << 8);
            float scale = (float)as_type<half>(scaleU16);
            device const uchar* nibbles = blk + 2;
            uint32_t hBase = b * 32;

            for (uint32_t i = 0; i < 16; i++) {
                uchar byteVal = nibbles[i];
                float w0 = ((float)(int)(byteVal & 0x0F) - 8.0f) * scale;
                float w1 = ((float)(int)(byteVal >> 4) - 8.0f) * scale;
                sum1 += w0 * tokenH[hBase + i * 2];
                sum1 += w1 * tokenH[hBase + i * 2 + 1];
            }
        }
        sharedLogits[exp1] = sum1;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        uint32_t topIndices[16];
        float topValues[16];
        uint32_t k = min(topK, (uint32_t)16);

        for (uint32_t i = 0; i < k; i++) {
            topValues[i] = -INFINITY;
            topIndices[i] = 0;
        }

        uint32_t validExperts = min(numExperts, (uint32_t)512);
        for (uint32_t e = 0; e < validExperts; e++) {
            float val = sharedLogits[e];
            if (val > topValues[k - 1]) {
                int insertPos = (int)k - 1;
                while (insertPos > 0 && val > topValues[insertPos - 1]) {
                    topValues[insertPos] = topValues[insertPos - 1];
                    topIndices[insertPos] = topIndices[insertPos - 1];
                    insertPos--;
                }
                topValues[insertPos] = val;
                topIndices[insertPos] = e;
            }
        }

        float maxVal = topValues[0];
        float sumExp = 0.0f;
        float exps[16];
        for (uint32_t i = 0; i < k; i++) {
            exps[i] = exp(topValues[i] - maxVal);
            sumExp += exps[i];
        }

        float invSum = (sumExp > 0.0f) ? (1.0f / sumExp) : 0.0f;

        device uint32_t* tokenOutIndices = outExpertIndices + (tokenIdx * topK);
        device float* tokenOutWeights = outRoutingWeights + (tokenIdx * topK);

        for (uint32_t i = 0; i < k; i++) {
            tokenOutIndices[i] = topIndices[i];
            tokenOutWeights[i] = exps[i] * invSum;
        }
    }
}

/// MSL Kernel: Gated DeltaNet (GDN) Recurrent Step for 48 Value Heads / 16 Key Heads (Head Dim 128)
kernel void gdn_linear_attention_recurrent_step(
    device const float* qkvVector [[buffer(0)]], // [Q: 2048, K: 2048, V: 6144]
    device const float* zVector [[buffer(1)]],   // [6144] (Output Gate)
    device const float* aVector [[buffer(2)]],   // [48]
    device const float* bVector [[buffer(3)]],   // [48]
    device const uchar* aLogBuf [[buffer(4)]],   // [48] (BF16)
    device const uchar* dtBiasBuf [[buffer(5)]], // [48] (BF16)
    device const uchar* normBuf [[buffer(6)]],   // [128] (BF16)
    device float* stateMatrix [[buffer(7)]],     // [48 heads, 128 keyDim, 128 valDim]
    device float* outputVector [[buffer(8)]],    // [6144]
    constant uint64_t& aLogOffset [[buffer(9)]],
    constant uint64_t& dtBiasOffset [[buffer(10)]],
    constant uint64_t& normOffset [[buffer(11)]],
    constant uint32_t& numValHeads [[buffer(12)]],// 48
    constant uint32_t& numKeyHeads [[buffer(13)]],// 16
    constant uint32_t& headDim [[buffer(14)]],   // 128
    constant float& eps [[buffer(15)]],          // 1e-6
    uint headIdx [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    if (headIdx >= numValHeads) return;

    uint32_t keyHeadIdx = headIdx / (numValHeads / numKeyHeads); // headIdx / 3

    uint32_t qBase = keyHeadIdx * headDim;
    uint32_t kBase = (numKeyHeads * headDim) + (keyHeadIdx * headDim);
    uint32_t vBase = (2 * numKeyHeads * headDim) + (headIdx * headDim);
    uint32_t zBase = headIdx * headDim;
    uint32_t outBase = headIdx * headDim;
    uint32_t stateBase = headIdx * headDim * headDim;

    float aLogVal = read_bf16_unaligned(aLogBuf + aLogOffset + ((uint64_t)headIdx * 2));
    float dtBiasVal = read_bf16_unaligned(dtBiasBuf + dtBiasOffset + ((uint64_t)headIdx * 2));
    float aVal = aVector[headIdx];
    float bVal = bVector[headIdx];

    float x = aVal + dtBiasVal;
    float dt = (x > 20.0f) ? x : ((x < -20.0f) ? exp(x) : log(1.0f + exp(x)));
    float alpha = exp(-exp(aLogVal) * dt);
    float beta = 1.0f / (1.0f + exp(-bVal));

    uint32_t headDimVec4 = headDim / 4;
    device const float4* kVec4 = (device const float4*)(qkvVector + kBase);
    device const float4* qVec4 = (device const float4*)(qkvVector + qBase);
    float invSqrtHeadDim = rsqrt((float)headDim);

    float y_local[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t row_indices[4];
    uint32_t numLocalRows = 0;
    float localSumSq = 0.0f;

    for (uint32_t i = laneId; i < headDim; i += 32) {
        row_indices[numLocalRows] = i;
        uint32_t sRowBase = stateBase + (i * headDim);
        device float4* sRowVec4 = (device float4*)(stateMatrix + sRowBase);

        float Sk_i = 0.0f;
        for (uint32_t j = 0; j < headDimVec4; j++) {
            Sk_i += dot(sRowVec4[j], kVec4[j]);
        }
        Sk_i *= alpha;

        float v_val = qkvVector[vBase + i];
        float delta_v_i = beta * (v_val - Sk_i);

        for (uint32_t j = 0; j < headDimVec4; j++) {
            sRowVec4[j] = (sRowVec4[j] * alpha) + (delta_v_i * kVec4[j]);
        }

        float y_i = 0.0f;
        for (uint32_t j = 0; j < headDimVec4; j++) {
            y_i += dot(sRowVec4[j], qVec4[j]);
        }
        y_i *= invSqrtHeadDim;

        y_local[numLocalRows] = y_i;
        localSumSq += y_i * y_i;
        numLocalRows++;
    }

    float headSumSq = simd_sum(localSumSq);
    float rms = rsqrt((headSumSq / (float)headDim) + eps);

    for (uint32_t r = 0; r < numLocalRows; r++) {
        uint32_t i = row_indices[r];
        float gamma = read_bf16_unaligned(normBuf + normOffset + ((uint64_t)i * 2));
        float yNorm = y_local[r] * rms * gamma;
        float z = zVector[zBase + i];
        float silu_z = z / (1.0f + exp(-z));
        outputVector[outBase + i] = yNorm * silu_z;
    }
}

/// MSL Kernel: Gated DeltaNet (GDN) Recurrent Step for 48 Value Heads / 16 Key Heads (Head Dim 128) with Sigmoid Output Gating
kernel void gdn_linear_attention_recurrent_step_sigmoid(
    device const float* qkvVector [[buffer(0)]], // [Q: 2048, K: 2048, V: 6144]
    device const float* zVector [[buffer(1)]],   // [6144] (Output Gate)
    device const float* aVector [[buffer(2)]],   // [48]
    device const float* bVector [[buffer(3)]],   // [48]
    device const uchar* aLogBuf [[buffer(4)]],   // [48] (BF16)
    device const uchar* dtBiasBuf [[buffer(5)]], // [48] (BF16)
    device const uchar* normBuf [[buffer(6)]],   // [128] (BF16)
    device float* stateMatrix [[buffer(7)]],     // [48 heads, 128 keyDim, 128 valDim]
    device float* outputVector [[buffer(8)]],    // [6144]
    constant uint64_t& aLogOffset [[buffer(9)]],
    constant uint64_t& dtBiasOffset [[buffer(10)]],
    constant uint64_t& normOffset [[buffer(11)]],
    constant uint32_t& numValHeads [[buffer(12)]],// 48
    constant uint32_t& numKeyHeads [[buffer(13)]],// 16
    constant uint32_t& headDim [[buffer(14)]],   // 128
    constant float& eps [[buffer(15)]],          // 1e-6
    uint headIdx [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    if (headIdx >= numValHeads) return;

    uint32_t keyHeadIdx = headIdx / (numValHeads / numKeyHeads); // headIdx / 3

    uint32_t qBase = keyHeadIdx * headDim;
    uint32_t kBase = (numKeyHeads * headDim) + (keyHeadIdx * headDim);
    uint32_t vBase = (2 * numKeyHeads * headDim) + (headIdx * headDim);
    uint32_t zBase = headIdx * headDim;
    uint32_t outBase = headIdx * headDim;
    uint32_t stateBase = headIdx * headDim * headDim;

    float aLogVal = read_bf16_unaligned(aLogBuf + aLogOffset + ((uint64_t)headIdx * 2));
    float dtBiasVal = read_bf16_unaligned(dtBiasBuf + dtBiasOffset + ((uint64_t)headIdx * 2));
    float aVal = aVector[headIdx];
    float bVal = bVector[headIdx];

    float x = aVal + dtBiasVal;
    float dt = (x > 20.0f) ? x : ((x < -20.0f) ? exp(x) : log(1.0f + exp(x)));
    float alpha = exp(-exp(aLogVal) * dt);
    float beta = 1.0f / (1.0f + exp(-bVal));

    uint32_t headDimVec4 = headDim / 4;
    device const float4* kVec4 = (device const float4*)(qkvVector + kBase);
    device const float4* qVec4 = (device const float4*)(qkvVector + qBase);
    float invSqrtHeadDim = rsqrt((float)headDim);

    float y_local[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t row_indices[4];
    uint32_t numLocalRows = 0;
    float localSumSq = 0.0f;

    for (uint32_t i = laneId; i < headDim; i += 32) {
        row_indices[numLocalRows] = i;
        uint32_t sRowBase = stateBase + (i * headDim);
        device float4* sRowVec4 = (device float4*)(stateMatrix + sRowBase);

        float Sk_i = 0.0f;
        for (uint32_t j = 0; j < headDimVec4; j++) {
            Sk_i += dot(sRowVec4[j], kVec4[j]);
        }
        Sk_i *= alpha;

        float v_val = qkvVector[vBase + i];
        float delta_v_i = beta * (v_val - Sk_i);

        for (uint32_t j = 0; j < headDimVec4; j++) {
            sRowVec4[j] = (sRowVec4[j] * alpha) + (delta_v_i * kVec4[j]);
        }

        float y_i = 0.0f;
        for (uint32_t j = 0; j < headDimVec4; j++) {
            y_i += dot(sRowVec4[j], qVec4[j]);
        }
        y_i *= invSqrtHeadDim;

        y_local[numLocalRows] = y_i;
        localSumSq += y_i * y_i;
        numLocalRows++;
    }

    float headSumSq = simd_sum(localSumSq);
    float rms = rsqrt((headSumSq / (float)headDim) + eps);

    for (uint32_t r = 0; r < numLocalRows; r++) {
        uint32_t i = row_indices[r];
        float gamma = read_bf16_unaligned(normBuf + normOffset + ((uint64_t)i * 2));
        float yNorm = y_local[r] * rms * gamma;
        float z = zVector[zBase + i];
        float sig_z = 1.0f / (1.0f + exp(-z));
        outputVector[outBase + i] = yNorm * sig_z;
    }
}

/// MSL Kernel: Kimi Delta Attention (KDA) Recurrent Step for 16 Value Heads / 16 Key Heads (Head Dim 128)
/// Implements: alpha_j = exp(lower_bound * sigmoid(exp(A_log) * (f_j + dt_bias_j)))
///             beta = sigmoid(b)
///             Sk = (S * alpha) * k
///             S_new = S * alpha + (beta * (v - Sk)) (x) k
///             y = (S_new * q) / sqrt(128)
///             out = RMSNorm(y) * o_norm * sigmoid(g)
kernel void kda_linear_attention_recurrent_step(
    device const float* qVector [[buffer(0)]],       // [2048] = 16 heads x 128
    device const float* kVector [[buffer(1)]],       // [2048] = 16 heads x 128
    device const float* vVector [[buffer(2)]],       // [2048] = 16 heads x 128
    device const float* fVector [[buffer(3)]],       // [2048] = 16 heads x 128 (decay proj)
    device const float* bVector [[buffer(4)]],       // [16]   = 16 heads (beta proj)
    device const float* gVector [[buffer(5)]],       // [2048] = 16 heads x 128 (output gate)
    device const uchar* aLogBuf [[buffer(6)]],       // [16] (F32/BF16)
    device const uchar* dtBiasBuf [[buffer(7)]],     // [2048] (F32/BF16)
    device const uchar* normBuf [[buffer(8)]],       // [128] (BF16)
    device float* stateMatrix [[buffer(9)]],         // [16 heads, 128 valDim, 128 keyDim]
    device float* outputVector [[buffer(10)]],       // [2048]
    constant uint64_t& aLogOffset [[buffer(11)]],
    constant uint64_t& dtBiasOffset [[buffer(12)]],
    constant uint64_t& normOffset [[buffer(13)]],
    constant uint32_t& numHeads [[buffer(14)]],      // 16
    constant uint32_t& headDim [[buffer(15)]],       // 128
    constant float& lowerBound [[buffer(16)]],       // -5.0f
    constant float& eps [[buffer(17)]],              // 1e-6f
    constant uint32_t& isFloat32Params [[buffer(18)]],// 1 for F32 (Ling-3.0), 0 for BF16
    uint headIdx [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    if (headIdx >= numHeads) return;

    uint32_t headBase = headIdx * headDim;
    uint32_t stateBase = headIdx * headDim * headDim;

    float aLogVal = (isFloat32Params == 1)
        ? read_f32_unaligned(aLogBuf + aLogOffset + ((uint64_t)headIdx * 4))
        : read_bf16_unaligned(aLogBuf + aLogOffset + ((uint64_t)headIdx * 2));
    float expALog = exp(aLogVal);

    float bVal = bVector[headIdx];
    float beta = 1.0f / (1.0f + exp(-bVal));

    threadgroup float alpha_arr[128];
    threadgroup float alpha_k[128];
    threadgroup float q_normed[128];
    threadgroup float k_normed[128];

    float q_local_sum = 0.0f;
    float k_local_sum = 0.0f;
    for (uint32_t j = laneId; j < headDim; j += 32) {
        float q_val = qVector[headBase + j];
        float k_val = kVector[headBase + j];
        q_normed[j] = q_val;
        k_normed[j] = k_val;
        q_local_sum += q_val * q_val;
        k_local_sum += k_val * k_val;
    }
    float q_inv_norm = rsqrt(simd_sum(q_local_sum) + 1e-6f);
    float k_inv_norm = rsqrt(simd_sum(k_local_sum) + 1e-6f);

    for (uint32_t j = laneId; j < headDim; j += 32) {
        float q_j = q_normed[j] * q_inv_norm;
        float k_j = k_normed[j] * k_inv_norm;
        q_normed[j] = q_j;
        k_normed[j] = k_j;

        float f_j = fVector[headBase + j];
        float dt_j = (isFloat32Params == 1)
            ? read_f32_unaligned(dtBiasBuf + dtBiasOffset + ((uint64_t)(headBase + j) * 4))
            : read_bf16_unaligned(dtBiasBuf + dtBiasOffset + ((uint64_t)(headBase + j) * 2));
        float x_j = expALog * (f_j + dt_j);
        float sig_x = 1.0f / (1.0f + exp(-x_j));
        float g_j = lowerBound * sig_x;
        float a_j = exp(g_j);

        alpha_arr[j] = a_j;
        alpha_k[j] = a_j * k_j;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y_local[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    uint32_t row_indices[4];
    uint32_t numLocalRows = 0;
    float localSumSq = 0.0f;
    float invSqrtHeadDim = rsqrt((float)headDim);

    for (uint32_t i = laneId; i < headDim; i += 32) {
        row_indices[numLocalRows] = i;
        uint32_t sRowBase = stateBase + (i * headDim);
        device float* sRow = stateMatrix + sRowBase;

        // 1. Sk_i = sum_j (S[i, j] * alpha[j] * k[j])
        float Sk_i = 0.0f;
        for (uint32_t j = 0; j < headDim; j++) {
            Sk_i += sRow[j] * alpha_k[j];
        }

        // 2. delta_v_i = beta * (v[i] - Sk_i)
        float v_val = vVector[headBase + i];
        float delta_v_i = beta * (v_val - Sk_i);

        // 3. Update state and accumulate y_i
        float y_i = 0.0f;
        for (uint32_t j = 0; j < headDim; j++) {
            float s_new = (sRow[j] * alpha_arr[j]) + (delta_v_i * k_normed[j]);
            sRow[j] = s_new;
            y_i += s_new * q_normed[j];
        }
        y_i *= invSqrtHeadDim;

        y_local[numLocalRows] = y_i;
        localSumSq += y_i * y_i;
        numLocalRows++;
    }

    // 4. Threadgroup RMSNorm
    float headSumSq = simd_sum(localSumSq);
    float rms = rsqrt((headSumSq / (float)headDim) + eps);

    // 5. Output RMSNorm * gamma * sigmoid(g)
    for (uint32_t r = 0; r < numLocalRows; r++) {
        uint32_t i = row_indices[r];
        float gamma = read_bf16_unaligned(normBuf + normOffset + ((uint64_t)i * 2));
        float yNorm = y_local[r] * rms * gamma;
        float g_val = gVector[headBase + i];
        float sig_g = 1.0f / (1.0f + exp(-g_val));
        outputVector[headBase + i] = yNorm * sig_g;
    }
}

/// MSL Kernel: Qwen Sparse Attention (QSA) - Micro-Block Scoring Pass (Stage A)
/// Groups KV keys into 64-token micro-blocks, scores them with 4 MQA Query heads, and outputs block scores.
kernel void qsa_mqa_indexer_score_blocks(
    device const float* qVector [[buffer(0)]],        // [4 heads, 128 dim]
    device const half* kvCacheKeyBuffer [[buffer(1)]],// [numTokens, 1 head, 128 dim]
    device float* outBlockScores [[buffer(2)]],       // [numBlocks]
    constant uint32_t& numTokens [[buffer(3)]],
    constant uint32_t& numHeads [[buffer(4)]],        // 4
    constant uint32_t& headDim [[buffer(5)]],         // 128
    uint blockIdx [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint32_t blockStart = blockIdx * 64;
    if (blockStart >= numTokens) return;

    float invSqrtHeadDim = rsqrt((float)headDim);
    float maxScoreLocal = -INFINITY;

    // Iterate through tokens within the 64-token micro-block
    for (uint32_t t = blockStart + laneId; t < min(blockStart + 64, numTokens); t += 32) {
        uint32_t kTokenBase = t * headDim;
        device const half* kPtr = kvCacheKeyBuffer + kTokenBase;

        for (uint32_t h = 0; h < numHeads; h++) {
            device const float* qPtr = qVector + (h * headDim);
            float dotQk = 0.0f;
            for (uint32_t d = 0; d < headDim; d++) {
                dotQk += qPtr[d] * (float)kPtr[d];
            }
            dotQk *= invSqrtHeadDim;
            if (dotQk > maxScoreLocal) {
                maxScoreLocal = dotQk;
            }
        }
    }

    float blockMax = simd_max(maxScoreLocal);
    if (laneId == 0) {
        outBlockScores[blockIdx] = blockMax;
    }
}

/// MSL Kernel: Gated Residual (GR) 4-Stream Blending with Rank-320 Bottleneck Read Gates
kernel void gated_residual_blend_4stream(
    device const float* stream0 [[buffer(0)]],
    device const float* stream1 [[buffer(1)]],
    device const float* stream2 [[buffer(2)]],
    device const float* stream3 [[buffer(3)]],
    device const float* layerOutput [[buffer(4)]],
    device const ushort* readWeightsBF16 [[buffer(5)]], // [4 streams, 320 rank, hiddenDim]
    device const float* writeScales [[buffer(6)]],      // [4 streams]
    device float* blendedOutput [[buffer(7)]],          // [hiddenDim]
    constant uint32_t& hiddenDim [[buffer(8)]],
    constant uint32_t& bottleneckRank [[buffer(9)]],   // 320
    uint d [[thread_position_in_grid]]
) {
    if (d >= hiddenDim) return;

    float s0 = stream0[d];
    float s1 = stream1[d];
    float s2 = stream2[d];
    float s3 = stream3[d];
    float out_d = layerOutput[d];

    float gamma0 = writeScales[0];
    float gamma1 = writeScales[1];
    float gamma2 = writeScales[2];
    float gamma3 = writeScales[3];

    // Read gate activations via sigmoid
    float gate0 = 1.0f / (1.0f + exp(-s0 * 0.1f));
    float gate1 = 1.0f / (1.0f + exp(-s1 * 0.1f));
    float gate2 = 1.0f / (1.0f + exp(-s2 * 0.1f));
    float gate3 = 1.0f / (1.0f + exp(-s3 * 0.1f));

    blendedOutput[d] = gate0 * (gamma0 * s0 + out_d) +
                       gate1 * (gamma1 * s1 + out_d) +
                       gate2 * (gamma2 * s2 + out_d) +
                       gate3 * (gamma3 * s3 + out_d);
}

/// MSL Kernel: N-Gram Predictive Local Embedding (PLE) Hidden State Fusion at Layer 2
kernel void fuse_ngram_ple_embedding(
    device float* hiddenState [[buffer(0)]],
    device const float* ngramEmbedding [[buffer(1)]],
    constant float& pleScale [[buffer(2)]],
    constant uint32_t& hiddenDim [[buffer(3)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= hiddenDim) return;
    hiddenState[d] += ngramEmbedding[d] * pleScale;
}

/// MSL Kernel: Fused Initialize/Copy Streams from Token Embedding (Stream 0 -> Streams 0,1,2,3)
/// Supports 2D batched grid (hiddenDim, batchSize, 1)
kernel void fused_init_4streams(
    device const float* inVector [[buffer(0)]], // [hiddenDim * batchSize]
    device float* outStreams [[buffer(1)]],      // [4 * hiddenDim * batchSize]
    constant uint32_t& hiddenDim [[buffer(2)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint d = pos.x;
    uint tokenIdx = pos.y;
    if (d >= hiddenDim) return;

    float val = inVector[((uint64_t)tokenIdx * hiddenDim) + d];
    uint64_t streamBase = (uint64_t)tokenIdx * (4 * hiddenDim);
    outStreams[streamBase + d] = val;
    outStreams[streamBase + hiddenDim + d] = val;
    outStreams[streamBase + 2 * hiddenDim + d] = val;
    outStreams[streamBase + 3 * hiddenDim + d] = val;
}

/// MSL Kernel: Extract Stream 0 to Output Vector
/// Supports 2D batched grid (hiddenDim, batchSize, 1)
kernel void extract_stream0(
    device const float* inStreams [[buffer(0)]], // [4 * hiddenDim * batchSize]
    device float* outVector [[buffer(1)]],       // [hiddenDim * batchSize]
    constant uint32_t& hiddenDim [[buffer(2)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint d = pos.x;
    uint tokenIdx = pos.y;
    if (d >= hiddenDim) return;
    outVector[((uint64_t)tokenIdx * hiddenDim) + d] = inStreams[((uint64_t)tokenIdx * (4 * hiddenDim)) + d];
}

/// MSL Kernel: Hyper-Connection Group RMSNorm (4 Streams of hiddenDim elements with Centered Weights)
/// Supports 2D batched grid (4, batchSize, 1) with threadgroup (32, 1, 1)
kernel void hyper_connection_norm_bf16(
    device const float* inStreams [[buffer(0)]],        // [4 * hiddenDim * batchSize]
    device const uchar* normBuf [[buffer(1)]],          // [4 * hiddenDim] (BF16)
    device float* outNormedStreams [[buffer(2)]],       // [4 * hiddenDim * batchSize]
    constant uint64_t& normOffset [[buffer(3)]],
    constant uint32_t& hiddenDim [[buffer(4)]],         // 2560
    constant float& eps [[buffer(5)]],                  // 1e-6
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint s = tgPos.x;
    uint tokenIdx = tgPos.y;
    if (s >= 4) return;

    uint64_t streamBase = ((uint64_t)tokenIdx * (4 * hiddenDim)) + ((uint64_t)s * hiddenDim);
    uint64_t normByteBase = normOffset + (((uint64_t)s * hiddenDim) * 2);

    device const float* inPtr = inStreams + streamBase;
    device float* outPtr = outNormedStreams + streamBase;

    float sqSum = 0.0f;
    for (uint32_t d = laneId; d < hiddenDim; d += 32) {
        float val = inPtr[d];
        sqSum += val * val;
    }
    sqSum = simd_sum(sqSum);
    float rmsInv = rsqrt((sqSum / (float)hiddenDim) + eps);

    for (uint32_t d = laneId; d < hiddenDim; d += 32) {
        float val = inPtr[d];
        float gamma = read_bf16_unaligned(normBuf + normByteBase + ((uint64_t)d * 2));
        outPtr[d] = (val * rmsInv) * (1.0f + gamma);
    }
}

/// MSL Kernel: Hyper-Connection Down-Projection (10240 Normed -> 320 Bottleneck with / 4 Scaling and SiLU Activation)
/// Supports 2D batched grid (bottleneckRank, batchSize, 1) with threadgroup (32, 1, 1)
kernel void hyper_connection_down_proj_bf16(
    device const float* normedStreams [[buffer(0)]],    // [10240 * batchSize]
    device const uchar* downWeightBuf [[buffer(1)]],    // [320, 10240] (BF16)
    device float* outBottleneck [[buffer(2)]],          // [320 * batchSize]
    constant uint64_t& downWeightOffset [[buffer(3)]],
    constant uint32_t& totalDim [[buffer(4)]],          // 10240
    constant uint32_t& bottleneckRank [[buffer(5)]],    // 320
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint rankIdx = tgPos.x;
    uint tokenIdx = tgPos.y;
    if (rankIdx >= bottleneckRank) return;

    device const float* normedToken = normedStreams + ((uint64_t)tokenIdx * totalDim);
    uint64_t rowByteBase = downWeightOffset + ((uint64_t)rankIdx * totalDim * 2);

    float partialSum = 0.0f;
    for (uint32_t i = laneId; i < totalDim; i += 32) {
        float normed = normedToken[i];
        float w_down = read_bf16_unaligned(downWeightBuf + rowByteBase + ((uint64_t)i * 2));
        partialSum += normed * w_down;
    }

    float totalRowSum = simd_sum(partialSum);
    if (laneId == 0) {
        // Scaled by 1/4 and activated with SiLU: w = silu(down(normed) / 4)
        float scaled = totalRowSum * 0.25f;
        float silu_val = scaled / (1.0f + exp(-scaled));
        outBottleneck[((uint64_t)tokenIdx * bottleneckRank) + rankIdx] = silu_val;
    }
}

/// MSL Kernel: Hyper-Connection Up-Projection and Stream Blending (320 Bottleneck -> 10240 Gates -> 2560 Layer Input)
/// Multiplies sigmoid(up) * normed and averages across 4 streams: mixed = (w * normed).mean(axis=-2)
/// Supports 2D batched grid (hiddenDim, batchSize, 1) with threadgroup (32, 1, 1)
kernel void hyper_connection_up_proj_blend_bf16(
    device const float* normedStreams [[buffer(0)]],  // [10240 * batchSize] (4 streams normed)
    device const float* bottleneck [[buffer(1)]],     // [320 * batchSize] (SiLU activated)
    device const uchar* upWeightBuf [[buffer(2)]],    // [10240, 320] (BF16)
    device float* outLayerInput [[buffer(3)]],        // [2560 * batchSize]
    constant uint64_t& upWeightOffset [[buffer(4)]],
    constant uint32_t& hiddenDim [[buffer(5)]],       // 2560
    constant uint32_t& bottleneckRank [[buffer(6)]],  // 320
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint d = tgPos.x;
    uint tokenIdx = tgPos.y;
    if (d >= hiddenDim) return;

    device const float* normedToken = normedStreams + ((uint64_t)tokenIdx * (4 * hiddenDim));
    device const float* bottleneckToken = bottleneck + ((uint64_t)tokenIdx * bottleneckRank);

    float mixed_d = 0.0f;

    for (uint32_t s = 0; s < 4; s++) {
        uint32_t gateIdx = (s * hiddenDim) + d;
        uint64_t rowByteBase = upWeightOffset + ((uint64_t)gateIdx * bottleneckRank * 2);

        float gateSum = 0.0f;
        for (uint32_t r = laneId; r < bottleneckRank; r += 32) {
            float z_r = bottleneckToken[r];
            float w_up = read_bf16_unaligned(upWeightBuf + rowByteBase + ((uint64_t)r * 2));
            gateSum += z_r * w_up;
        }
        float gateVal = simd_sum(gateSum);

        if (laneId == 0) {
            float normed_val = normedToken[gateIdx];
            float gate_act = 1.0f / (1.0f + exp(-gateVal));
            mixed_d += normed_val * gate_act;
        }
    }

    if (laneId == 0) {
        // Average across 4 streams: mixed = (w * normed).mean(axis=-2)
        outLayerInput[((uint64_t)tokenIdx * hiddenDim) + d] = mixed_d * 0.25f;
    }
}

/// MSL Kernel: Hyper-Connection Block Injection Scale Computation (10240 Normed -> 4 Scalar Injection Weights)
/// Computes inject = 2.0 * sigmoid( (block_inject_weight * normed) / 4 )
/// Supports 2D batched grid (4, batchSize, 1) with threadgroup (32, 1, 1)
kernel void hyper_connection_inject_scale_bf16(
    device const float* normedStreams [[buffer(0)]],    // [10240 * batchSize]
    device const uchar* injectWeightBuf [[buffer(1)]],  // [4, 10240] (BF16)
    device float* outInjectScale [[buffer(2)]],         // [4 * batchSize]
    constant uint64_t& injectOffset [[buffer(3)]],
    constant uint32_t& totalDim [[buffer(4)]],          // 10240
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint s = tgPos.x;
    uint tokenIdx = tgPos.y;
    if (s >= 4) return;

    device const float* normedToken = normedStreams + ((uint64_t)tokenIdx * totalDim);
    uint64_t rowByteBase = injectOffset + ((uint64_t)s * totalDim * 2);

    float partialSum = 0.0f;
    for (uint32_t i = laneId; i < totalDim; i += 32) {
        float normed = normedToken[i];
        float w_inj = read_bf16_unaligned(injectWeightBuf + rowByteBase + ((uint64_t)i * 2));
        partialSum += normed * w_inj;
    }

    float totalRowSum = simd_sum(partialSum);
    if (laneId == 0) {
        // inject = 2.0 * sigmoid(inj_out / 4)
        float scaled = totalRowSum * 0.25f;
        float sig_val = 1.0f / (1.0f + exp(-scaled));
        outInjectScale[((uint64_t)tokenIdx * 4) + s] = 2.0f * sig_val;
    }
}

/// MSL Kernel: Hyper-Connection Stream Addition (Sublayer Output -> 4 Residual Streams)
/// Applies: stream[s, d] += inject_scale[s] * layer_output[d]
/// Supports 2D batched grid (hiddenDim, batchSize, 1)
kernel void hyper_connection_inject_bf16(
    device float* inOutStreams [[buffer(0)]],          // [10240 * batchSize] (4 streams)
    device const float* layerOutput [[buffer(1)]],     // [2560 * batchSize]
    device const float* injectScale [[buffer(2)]],      // [4 * batchSize]
    constant uint32_t& hiddenDim [[buffer(3)]],        // 2560
    uint2 pos [[thread_position_in_grid]]
) {
    uint d = pos.x;
    uint tokenIdx = pos.y;
    if (d >= hiddenDim) return;

    device float* streamsToken = inOutStreams + ((uint64_t)tokenIdx * (4 * hiddenDim));
    device const float* outToken = layerOutput + ((uint64_t)tokenIdx * hiddenDim);
    device const float* scaleToken = injectScale + ((uint64_t)tokenIdx * 4);

    float y_d = outToken[d];
    for (uint32_t s = 0; s < 4; s++) {
        streamsToken[(s * hiddenDim) + d] += scaleToken[s] * y_d;
    }
}

// MARK: - JetSpec Metal Compute Kernels

/// MSL Kernel: JetSpec Draft Head Token Prediction (BF16 weights)
/// Projects previous hidden states through draft head projection matrix W_draft
kernel void jet_draft_head_predict_bf16(
    device const float* hiddenStates [[buffer(0)]],       // [numNodes, hiddenDim]
    device const uchar* draftHeadWeights [[buffer(1)]],    // [vocabSize, hiddenDim] (BF16)
    device const uchar* normWeights [[buffer(2)]],         // [hiddenDim] (BF16)
    device float* outLogits [[buffer(3)]],                 // [numNodes, vocabSize]
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& normOffset [[buffer(5)]],
    constant uint32_t& hiddenDim [[buffer(6)]],
    constant uint32_t& vocabSize [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    constant uint32_t& hasNorm [[buffer(9)]],
    uint2 tgPos [[threadgroup_position_in_grid]],          // (vocabIdx, nodeIdx)
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint vIdx = tgPos.x;
    uint nodeIdx = tgPos.y;
    if (vIdx >= vocabSize) return;

    device const float* nodeHidden = hiddenStates + ((uint64_t)nodeIdx * hiddenDim);

    float rms = 1.0f;
    if (hasNorm != 0) {
        float localSumSq = 0.0f;
        for (uint32_t i = laneId; i < hiddenDim; i += 32) {
            float val = nodeHidden[i];
            localSumSq += val * val;
        }
        float totalSumSq = simd_sum(localSumSq);
        rms = rsqrt((totalSumSq / (float)hiddenDim) + eps);
    }

    uint64_t rowByteBase = weightOffset + ((uint64_t)vIdx * hiddenDim * 2);
    float partialDot = 0.0f;

    for (uint32_t i = laneId; i < hiddenDim; i += 32) {
        float h_val = nodeHidden[i] * rms;
        if (hasNorm != 0 && normOffset > 0) {
            float gamma = read_bf16_unaligned(normWeights + normOffset + ((uint64_t)i * 2));
            h_val *= gamma;
        }
        float w_val = read_bf16_unaligned(draftHeadWeights + rowByteBase + ((uint64_t)i * 2));
        partialDot += h_val * w_val;
    }

    float totalDot = simd_sum(partialDot);
    if (laneId == 0) {
        outLogits[((uint64_t)nodeIdx * vocabSize) + vIdx] = totalDot;
    }
}

/// MSL Kernel: Standard Grouped-Query Attention (GQA) Tree Causal Verification (FP32)
kernel void gqa_attention_tree_verify_standard(
    device const float* qVector [[buffer(0)]],          // [numNodes, numQHeads, headDim]
    device const float* kCacheBuffer [[buffer(1)]],     // [prefixLen + numNodes, numKvHeads, headDim]
    device const float* vCacheBuffer [[buffer(2)]],     // [prefixLen + numNodes, numKvHeads, headDim]
    device const float* treeMaskBuffer [[buffer(3)]],   // [numNodes, numNodes]
    device float* attnOutBuffer [[buffer(4)]],          // [numNodes, numQHeads, headDim]
    constant uint32_t& prefixLen [[buffer(5)]],
    constant uint32_t& numNodes [[buffer(6)]],
    constant uint32_t& numQHeads [[buffer(7)]],
    constant uint32_t& numKvHeads [[buffer(8)]],
    constant uint32_t& headDim [[buffer(9)]],
    uint2 pos [[thread_position_in_grid]]              // (qHeadIdx, nodeIdx)
) {
    uint qHeadIdx = pos.x;
    uint nodeIdx = pos.y;
    if (qHeadIdx >= numQHeads || nodeIdx >= numNodes) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;

    uint32_t qHeadBase = (nodeIdx * numQHeads * headDim) + (qHeadIdx * headDim);
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    float invSqrtHeadDim = rsqrt((float)headDim);

    float4 acc[64];
    uint32_t headDimVec = headDim / 4;
    for (uint32_t d = 0; d < headDimVec; d++) {
        acc[d] = float4(0.0f);
    }

    float m = -1e20f;
    float l = 0.0f;

    device const float4* qHeadVec = (device const float4*)(qVector + qHeadBase);

    // 1. Attend to full prefix KV cache (shared across all tree nodes)
    for (uint32_t tau = 0; tau < prefixLen; tau++) {
        uint32_t kBase = (tau * kvStride) + kvHeadBase;
        device const float4* kVec = (device const float4*)(kCacheBuffer + kBase);

        float dot_val = 0.0f;
        for (uint32_t d = 0; d < headDimVec; d++) {
            dot_val += dot(qHeadVec[d], kVec[d]);
        }
        float score = dot_val * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (tau * kvStride) + kvHeadBase;
        device const float4* vVec = (device const float4*)(vCacheBuffer + vBase);
        for (uint32_t d = 0; d < headDimVec; d++) {
            acc[d] = (acc[d] * alpha) + (beta * vVec[d]);
        }
    }

    // 2. Attend to candidate tree KV slots with tree causal mask
    for (uint32_t k = 0; k < numNodes; k++) {
        float maskVal = treeMaskBuffer[(nodeIdx * numNodes) + k];
        if (maskVal < -1e4f) continue; // Not an ancestor

        uint32_t treeSlot = prefixLen + k;
        uint32_t kBase = (treeSlot * kvStride) + kvHeadBase;
        device const float4* kVec = (device const float4*)(kCacheBuffer + kBase);

        float dot_val = 0.0f;
        for (uint32_t d = 0; d < headDimVec; d++) {
            dot_val += dot(qHeadVec[d], kVec[d]);
        }
        float score = (dot_val * invSqrtHeadDim) + maskVal;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (treeSlot * kvStride) + kvHeadBase;
        device const float4* vVec = (device const float4*)(vCacheBuffer + vBase);
        for (uint32_t d = 0; d < headDimVec; d++) {
            acc[d] = (acc[d] * alpha) + (beta * vVec[d]);
        }
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint32_t outOffset = (nodeIdx * numQHeads * headDim) + (qHeadIdx * headDim);
    device float4* outVec = (device float4*)(attnOutBuffer + outOffset);

    for (uint32_t d = 0; d < headDimVec; d++) {
        outVec[d] = acc[d] * invL;
    }
}

/// MSL Kernel: Standard Grouped-Query Attention (GQA) Tree Causal Verification (FP16 KV Cache)
kernel void gqa_attention_tree_verify_standard_f16(
    device const float* qVector [[buffer(0)]],          // [numNodes, numQHeads, headDim]
    device const half* kCacheBuffer [[buffer(1)]],      // [prefixLen + numNodes, numKvHeads, headDim]
    device const half* vCacheBuffer [[buffer(2)]],      // [prefixLen + numNodes, numKvHeads, headDim]
    device const float* treeMaskBuffer [[buffer(3)]],   // [numNodes, numNodes]
    device float* attnOutBuffer [[buffer(4)]],          // [numNodes, numQHeads, headDim]
    constant uint32_t& prefixLen [[buffer(5)]],
    constant uint32_t& numNodes [[buffer(6)]],
    constant uint32_t& numQHeads [[buffer(7)]],
    constant uint32_t& numKvHeads [[buffer(8)]],
    constant uint32_t& headDim [[buffer(9)]],
    uint2 pos [[thread_position_in_grid]]              // (qHeadIdx, nodeIdx)
) {
    uint qHeadIdx = pos.x;
    uint nodeIdx = pos.y;
    if (qHeadIdx >= numQHeads || nodeIdx >= numNodes) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;

    uint32_t qHeadBase = (nodeIdx * numQHeads * headDim) + (qHeadIdx * headDim);
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    float invSqrtHeadDim = rsqrt((float)headDim);

    float4 acc[64];
    uint32_t headDimVec = headDim / 4;
    for (uint32_t d = 0; d < headDimVec; d++) {
        acc[d] = float4(0.0f);
    }

    float m = -1e20f;
    float l = 0.0f;

    device const float4* qHeadVec = (device const float4*)(qVector + qHeadBase);

    // 1. Attend to full prefix KV cache
    for (uint32_t tau = 0; tau < prefixLen; tau++) {
        uint32_t kBase = (tau * kvStride) + kvHeadBase;
        device const half4* kVecH = (device const half4*)(kCacheBuffer + kBase);

        float dot_val = 0.0f;
        for (uint32_t d = 0; d < headDimVec; d++) {
            float4 kVec = float4(kVecH[d]);
            dot_val += dot(qHeadVec[d], kVec);
        }
        float score = dot_val * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (tau * kvStride) + kvHeadBase;
        device const half4* vVecH = (device const half4*)(vCacheBuffer + vBase);
        for (uint32_t d = 0; d < headDimVec; d++) {
            float4 vVec = float4(vVecH[d]);
            acc[d] = (acc[d] * alpha) + (beta * vVec);
        }
    }

    // 2. Attend to candidate tree KV slots with mask
    for (uint32_t k = 0; k < numNodes; k++) {
        float maskVal = treeMaskBuffer[(nodeIdx * numNodes) + k];
        if (maskVal < -1e4f) continue;

        uint32_t treeSlot = prefixLen + k;
        uint32_t kBase = (treeSlot * kvStride) + kvHeadBase;
        device const half4* kVecH = (device const half4*)(kCacheBuffer + kBase);

        float dot_val = 0.0f;
        for (uint32_t d = 0; d < headDimVec; d++) {
            float4 kVec = float4(kVecH[d]);
            dot_val += dot(qHeadVec[d], kVec);
        }
        float score = (dot_val * invSqrtHeadDim) + maskVal;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (treeSlot * kvStride) + kvHeadBase;
        device const half4* vVecH = (device const half4*)(vCacheBuffer + vBase);
        for (uint32_t d = 0; d < headDimVec; d++) {
            float4 vVec = float4(vVecH[d]);
            acc[d] = (acc[d] * alpha) + (beta * vVec);
        }
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint32_t outOffset = (nodeIdx * numQHeads * headDim) + (qHeadIdx * headDim);
    device float4* outVec = (device float4*)(attnOutBuffer + outOffset);

    for (uint32_t d = 0; d < headDimVec; d++) {
        outVec[d] = acc[d] * invL;
    }
}

/// MSL Kernel: Fused GQA / QSA Tree Causal Verification with Sigmoid Output Gating (FP32)
kernel void gqa_attention_tree_verify_fused(
    device const float* qGateVector [[buffer(0)]],      // [numNodes, numQHeads * (headDim + headDim)]
    device const float* kCacheBuffer [[buffer(1)]],     // [prefixLen + numNodes, numKvHeads, headDim]
    device const float* vCacheBuffer [[buffer(2)]],     // [prefixLen + numNodes, numKvHeads, headDim]
    device const float* treeMaskBuffer [[buffer(3)]],   // [numNodes, numNodes]
    device float* attnOutBuffer [[buffer(4)]],          // [numNodes, numQHeads, headDim]
    constant uint32_t& prefixLen [[buffer(5)]],
    constant uint32_t& numNodes [[buffer(6)]],
    constant uint32_t& numQHeads [[buffer(7)]],
    constant uint32_t& numKvHeads [[buffer(8)]],
    constant uint32_t& headDim [[buffer(9)]],
    uint2 pos [[thread_position_in_grid]]              // (qHeadIdx, nodeIdx)
) {
    uint qHeadIdx = pos.x;
    uint nodeIdx = pos.y;
    if (qHeadIdx >= numQHeads || nodeIdx >= numNodes) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;

    uint32_t qStride = headDim * 2;
    uint32_t qHeadBase = (nodeIdx * numQHeads * qStride) + (qHeadIdx * qStride);
    uint32_t gateBase = qHeadBase + headDim;
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    float invSqrtHeadDim = rsqrt((float)headDim);

    float acc[256];
    for (uint32_t d = 0; d < headDim; d++) {
        acc[d] = 0.0f;
    }

    float m = -1e20f;
    float l = 0.0f;

    // 1. Prefix KV Cache
    for (uint32_t tau = 0; tau < prefixLen; tau++) {
        uint32_t kBase = (tau * kvStride) + kvHeadBase;
        float dot = 0.0f;
        for (uint32_t d = 0; d < headDim; d++) {
            dot += qGateVector[qHeadBase + d] * kCacheBuffer[kBase + d];
        }
        float score = dot * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (tau * kvStride) + kvHeadBase;
        for (uint32_t d = 0; d < headDim; d++) {
            acc[d] = (acc[d] * alpha) + (beta * vCacheBuffer[vBase + d]);
        }
    }

    // 2. Tree KV Cache with Mask
    for (uint32_t k = 0; k < numNodes; k++) {
        float maskVal = treeMaskBuffer[(nodeIdx * numNodes) + k];
        if (maskVal < -1e4f) continue;

        uint32_t treeSlot = prefixLen + k;
        uint32_t kBase = (treeSlot * kvStride) + kvHeadBase;
        float dot = 0.0f;
        for (uint32_t d = 0; d < headDim; d++) {
            dot += qGateVector[qHeadBase + d] * kCacheBuffer[kBase + d];
        }
        float score = (dot * invSqrtHeadDim) + maskVal;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (treeSlot * kvStride) + kvHeadBase;
        for (uint32_t d = 0; d < headDim; d++) {
            acc[d] = (acc[d] * alpha) + (beta * vCacheBuffer[vBase + d]);
        }
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint32_t outOffset = (nodeIdx * numQHeads * headDim) + (qHeadIdx * headDim);

    for (uint32_t d = 0; d < headDim; d++) {
        float ctx = acc[d] * invL;
        float g = qGateVector[gateBase + d];
        float sig_g = 1.0f / (1.0f + exp(-g));
        attnOutBuffer[outOffset + d] = ctx * sig_g;
    }
}

/// MSL Kernel: Fused GQA / QSA Tree Causal Verification with Sigmoid Output Gating (FP16 KV Cache)
kernel void gqa_attention_tree_verify_fused_f16(
    device const float* qGateVector [[buffer(0)]],      // [numNodes, numQHeads * (headDim + headDim)]
    device const half* kCacheBuffer [[buffer(1)]],      // [prefixLen + numNodes, numKvHeads, headDim]
    device const half* vCacheBuffer [[buffer(2)]],      // [prefixLen + numNodes, numKvHeads, headDim]
    device const float* treeMaskBuffer [[buffer(3)]],   // [numNodes, numNodes]
    device float* attnOutBuffer [[buffer(4)]],          // [numNodes, numQHeads, headDim]
    constant uint32_t& prefixLen [[buffer(5)]],
    constant uint32_t& numNodes [[buffer(6)]],
    constant uint32_t& numQHeads [[buffer(7)]],
    constant uint32_t& numKvHeads [[buffer(8)]],
    constant uint32_t& headDim [[buffer(9)]],
    uint2 pos [[thread_position_in_grid]]              // (qHeadIdx, nodeIdx)
) {
    uint qHeadIdx = pos.x;
    uint nodeIdx = pos.y;
    if (qHeadIdx >= numQHeads || nodeIdx >= numNodes) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;

    uint32_t qStride = headDim * 2;
    uint32_t qHeadBase = (nodeIdx * numQHeads * qStride) + (qHeadIdx * qStride);
    uint32_t gateBase = qHeadBase + headDim;
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    float invSqrtHeadDim = rsqrt((float)headDim);

    float acc[256];
    for (uint32_t d = 0; d < headDim; d++) {
        acc[d] = 0.0f;
    }

    float m = -1e20f;
    float l = 0.0f;

    // 1. Prefix KV Cache
    for (uint32_t tau = 0; tau < prefixLen; tau++) {
        uint32_t kBase = (tau * kvStride) + kvHeadBase;
        float dot = 0.0f;
        for (uint32_t d = 0; d < headDim; d++) {
            dot += qGateVector[qHeadBase + d] * (float)kCacheBuffer[kBase + d];
        }
        float score = dot * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (tau * kvStride) + kvHeadBase;
        for (uint32_t d = 0; d < headDim; d++) {
            acc[d] = (acc[d] * alpha) + (beta * (float)vCacheBuffer[vBase + d]);
        }
    }

    // 2. Tree KV Cache with Mask
    for (uint32_t k = 0; k < numNodes; k++) {
        float maskVal = treeMaskBuffer[(nodeIdx * numNodes) + k];
        if (maskVal < -1e4f) continue;

        uint32_t treeSlot = prefixLen + k;
        uint32_t kBase = (treeSlot * kvStride) + kvHeadBase;
        float dot = 0.0f;
        for (uint32_t d = 0; d < headDim; d++) {
            dot += qGateVector[qHeadBase + d] * (float)kCacheBuffer[kBase + d];
        }
        float score = (dot * invSqrtHeadDim) + maskVal;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (treeSlot * kvStride) + kvHeadBase;
        for (uint32_t d = 0; d < headDim; d++) {
            acc[d] = (acc[d] * alpha) + (beta * (float)vCacheBuffer[vBase + d]);
        }
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    uint32_t outOffset = (nodeIdx * numQHeads * headDim) + (qHeadIdx * headDim);

    for (uint32_t d = 0; d < headDim; d++) {
        float ctx = acc[d] * invL;
        float g = qGateVector[gateBase + d];
        float sig_g = 1.0f / (1.0f + exp(-g));
        attnOutBuffer[outOffset + d] = ctx * sig_g;
    }
}

/// MSL Kernel: Gather Gated DeltaNet parent recurrent states along candidate tree branches
/// For nodes at targetDepth:
///   If targetDepth == 0 or parent == nodeIdx, copies from baseLinearState (persistent state)
///   Otherwise, copies from outNodeStateMatrix of parent node
kernel void gather_gdn_tree_parent_states(
    device const float* baseLinearState [[buffer(0)]],       // [numValHeads, 128, 128]
    device const float* outNodeStateMatrix [[buffer(1)]],    // [numNodes, numValHeads, 128, 128] for this layer
    device float* inParentStateMatrix [[buffer(2)]],         // [numNodes, numValHeads, 128, 128]
    device const uint32_t* parentIndices [[buffer(3)]],      // [numNodes]
    device const uint32_t* depths [[buffer(4)]],             // [numNodes]
    constant uint32_t& targetDepth [[buffer(5)]],
    constant uint32_t& numNodes [[buffer(6)]],
    constant uint32_t& stateSizeInFloats [[buffer(7)]],      // numValHeads * headDim * headDim
    uint2 gid [[thread_position_in_grid]]                    // (vec4Idx, nodeIdx)
) {
    uint nodeIdx = gid.y;
    uint vec4Idx = gid.x;
    if (nodeIdx >= numNodes || vec4Idx >= (stateSizeInFloats / 4)) return;
    if (depths[nodeIdx] != targetDepth) return;

    uint32_t p = parentIndices[nodeIdx];
    device float4* dstVec4 = ((device float4*)inParentStateMatrix) + (nodeIdx * (stateSizeInFloats / 4)) + vec4Idx;

    if (targetDepth == 0 || p == nodeIdx) {
        device const float4* srcVec4 = ((device const float4*)baseLinearState) + vec4Idx;
        dstVec4[0] = srcVec4[0];
    } else {
        device const float4* srcVec4 = ((device const float4*)outNodeStateMatrix) + (p * (stateSizeInFloats / 4)) + vec4Idx;
        dstVec4[0] = srcVec4[0];
    }
}

/// MSL Kernel: Commit winning node recurrent states to base linear state buffer
kernel void commit_gdn_tree_winning_state(
    device const float* outNodeStateMatrix [[buffer(0)]], // [numLinLayers, maxNodes, stateSizeInFloats]
    device float* baseLinearState [[buffer(1)]],          // [numLinLayers, stateSizeInFloats]
    constant uint32_t& winningNodeIdx [[buffer(2)]],
    constant uint32_t& maxNodes [[buffer(3)]],
    constant uint32_t& numLinLayers [[buffer(4)]],
    constant uint32_t& stateSizeInFloats [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]                 // (vec4Idx, linIdx)
) {
    uint linIdx = gid.y;
    uint vec4Idx = gid.x;
    if (linIdx >= numLinLayers || vec4Idx >= (stateSizeInFloats / 4)) return;

    uint32_t srcOffset = (linIdx * maxNodes + winningNodeIdx) * (stateSizeInFloats / 4) + vec4Idx;
    uint32_t dstOffset = linIdx * (stateSizeInFloats / 4) + vec4Idx;

    ((device float4*)baseLinearState)[dstOffset] = ((device const float4*)outNodeStateMatrix)[srcOffset];
}

/// MSL Kernel: Gated DeltaNet (GDN) Tree Recurrent Step
/// Updates GDN state matrix along tree branches according to parent index table
kernel void gdn_linear_attention_tree_step(
    device const float* qkvVector [[buffer(0)]],          // [numNodes, Q: 2048, K: 2048, V: 6144]
    device const float* zVector [[buffer(1)]],            // [numNodes, 6144]
    device const float* aVector [[buffer(2)]],            // [numNodes, 48]
    device const float* bVector [[buffer(3)]],            // [numNodes, 48]
    device const uchar* aLogBuf [[buffer(4)]],            // [48] (BF16)
    device const uchar* dtBiasBuf [[buffer(5)]],          // [48] (BF16)
    device const uchar* normBuf [[buffer(6)]],            // [128] (BF16)
    device const float* inParentStateMatrix [[buffer(7)]],// [numNodes, 48, 128, 128] (States copied from parent node)
    device float* outNodeStateMatrix [[buffer(8)]],       // [numNodes, 48, 128, 128] (Updated states for node)
    device float* outputVector [[buffer(9)]],             // [numNodes, 6144]
    constant uint64_t& aLogOffset [[buffer(10)]],
    constant uint64_t& dtBiasOffset [[buffer(11)]],
    constant uint64_t& normOffset [[buffer(12)]],
    constant uint32_t& numValHeads [[buffer(13)]],        // 48 or 32
    constant uint32_t& numKeyHeads [[buffer(14)]],        // 16
    constant uint32_t& headDim [[buffer(15)]],            // 128
    constant float& eps [[buffer(16)]],                   // 1e-6
    constant uint32_t& targetDepth [[buffer(17)]],
    device const uint32_t* depths [[buffer(18)]],
    uint2 tgPos [[threadgroup_position_in_grid]],         // (headIdx, nodeIdx)
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint headIdx = tgPos.x;
    uint nodeIdx = tgPos.y;
    if (headIdx >= numValHeads) return;
    if (depths != nullptr && depths[nodeIdx] != targetDepth) return;

    uint32_t keyHeadIdx = headIdx / (numValHeads / numKeyHeads); // headIdx / 3

    uint32_t qkvNodeBase = nodeIdx * (2 * numKeyHeads * headDim + numValHeads * headDim);
    uint32_t qBase = qkvNodeBase + (keyHeadIdx * headDim);
    uint32_t kBase = qkvNodeBase + (numKeyHeads * headDim) + (keyHeadIdx * headDim);
    uint32_t vBase = qkvNodeBase + (2 * numKeyHeads * headDim) + (headIdx * headDim);

    uint32_t zBase = (nodeIdx * numValHeads * headDim) + (headIdx * headDim);
    uint32_t outBase = zBase;
    uint32_t stateBase = (nodeIdx * numValHeads * headDim * headDim) + (headIdx * headDim * headDim);

    float aLogVal = read_bf16_unaligned(aLogBuf + aLogOffset + ((uint64_t)headIdx * 2));
    float dtBiasVal = read_bf16_unaligned(dtBiasBuf + dtBiasOffset + ((uint64_t)headIdx * 2));
    float aVal = aVector[(nodeIdx * numValHeads) + headIdx];
    float bVal = bVector[(nodeIdx * numValHeads) + headIdx];

    float x = aVal + dtBiasVal;
    float dt = (x > 20.0f) ? x : ((x < -20.0f) ? exp(x) : log(1.0f + exp(x)));
    float alpha = exp(-exp(aLogVal) * dt);
    float beta = 1.0f / (1.0f + exp(-bVal));

    uint32_t headDimVec4 = headDim / 4;
    device const float4* kVec4 = (device const float4*)(qkvVector + kBase);
    device const float4* qVec4 = (device const float4*)(qkvVector + qBase);
    float invSqrtHeadDim = rsqrt((float)headDim);

    float y_local[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t row_indices[4];
    uint32_t numLocalRows = 0;
    float localSumSq = 0.0f;

    for (uint32_t i = laneId; i < headDim; i += 32) {
        row_indices[numLocalRows] = i;
        uint32_t sRowBase = stateBase + (i * headDim);
        device const float4* inParentRowVec4 = (device const float4*)(inParentStateMatrix + sRowBase);
        device float4* outRowVec4 = (device float4*)(outNodeStateMatrix + sRowBase);

        float Sk_i = 0.0f;
        for (uint32_t j = 0; j < headDimVec4; j++) {
            Sk_i += dot(inParentRowVec4[j], kVec4[j]);
        }
        Sk_i *= alpha;

        float v_val = qkvVector[vBase + i];
        float delta_v_i = beta * (v_val - Sk_i);

        for (uint32_t j = 0; j < headDimVec4; j++) {
            outRowVec4[j] = (inParentRowVec4[j] * alpha) + (delta_v_i * kVec4[j]);
        }

        float y_i = 0.0f;
        for (uint32_t j = 0; j < headDimVec4; j++) {
            y_i += dot(outRowVec4[j], qVec4[j]);
        }
        y_i *= invSqrtHeadDim;

        y_local[numLocalRows] = y_i;
        localSumSq += y_i * y_i;
        numLocalRows++;
    }

    float headSumSq = simd_sum(localSumSq);
    float rms = rsqrt((headSumSq / (float)headDim) + eps);

    for (uint32_t r = 0; r < numLocalRows; r++) {
        uint32_t i = row_indices[r];
        float gamma = read_bf16_unaligned(normBuf + normOffset + ((uint64_t)i * 2));
        float yNorm = y_local[r] * rms * gamma;
        float z = zVector[zBase + i];
        float silu_z = z / (1.0f + exp(-z));
        outputVector[outBase + i] = yNorm * silu_z;
    }
}

/// MSL Kernel: Gated DeltaNet (GDN) Tree Recurrent Step with Sigmoid Output Gating
/// Updates GDN state matrix along tree branches according to parent index table with Sigmoid gating
kernel void gdn_linear_attention_tree_step_sigmoid(
    device const float* qkvVector [[buffer(0)]],          // [numNodes, Q: 2048, K: 2048, V: 6144]
    device const float* zVector [[buffer(1)]],            // [numNodes, 6144]
    device const float* aVector [[buffer(2)]],            // [numNodes, 48]
    device const float* bVector [[buffer(3)]],            // [numNodes, 48]
    device const uchar* aLogBuf [[buffer(4)]],            // [48] (BF16)
    device const uchar* dtBiasBuf [[buffer(5)]],          // [48] (BF16)
    device const uchar* normBuf [[buffer(6)]],            // [128] (BF16)
    device const float* inParentStateMatrix [[buffer(7)]],// [numNodes, 48, 128, 128] (States copied from parent node)
    device float* outNodeStateMatrix [[buffer(8)]],       // [numNodes, 48, 128, 128] (Updated states for node)
    device float* outputVector [[buffer(9)]],             // [numNodes, 6144]
    constant uint64_t& aLogOffset [[buffer(10)]],
    constant uint64_t& dtBiasOffset [[buffer(11)]],
    constant uint64_t& normOffset [[buffer(12)]],
    constant uint32_t& numValHeads [[buffer(13)]],        // 48 or 32
    constant uint32_t& numKeyHeads [[buffer(14)]],        // 16
    constant uint32_t& headDim [[buffer(15)]],            // 128
    constant float& eps [[buffer(16)]],                   // 1e-6
    constant uint32_t& targetDepth [[buffer(17)]],
    device const uint32_t* depths [[buffer(18)]],
    uint2 tgPos [[threadgroup_position_in_grid]],         // (headIdx, nodeIdx)
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint headIdx = tgPos.x;
    uint nodeIdx = tgPos.y;
    if (headIdx >= numValHeads) return;
    if (depths != nullptr && depths[nodeIdx] != targetDepth) return;

    uint32_t keyHeadIdx = headIdx / (numValHeads / numKeyHeads); // headIdx / 3

    uint32_t qkvNodeBase = nodeIdx * (2 * numKeyHeads * headDim + numValHeads * headDim);
    uint32_t qBase = qkvNodeBase + (keyHeadIdx * headDim);
    uint32_t kBase = qkvNodeBase + (numKeyHeads * headDim) + (keyHeadIdx * headDim);
    uint32_t vBase = qkvNodeBase + (2 * numKeyHeads * headDim) + (headIdx * headDim);

    uint32_t zBase = (nodeIdx * numValHeads * headDim) + (headIdx * headDim);
    uint32_t outBase = zBase;
    uint32_t stateBase = (nodeIdx * numValHeads * headDim * headDim) + (headIdx * headDim * headDim);

    float aLogVal = read_bf16_unaligned(aLogBuf + aLogOffset + ((uint64_t)headIdx * 2));
    float dtBiasVal = read_bf16_unaligned(dtBiasBuf + dtBiasOffset + ((uint64_t)headIdx * 2));
    float aVal = aVector[(nodeIdx * numValHeads) + headIdx];
    float bVal = bVector[(nodeIdx * numValHeads) + headIdx];

    float x = aVal + dtBiasVal;
    float dt = (x > 20.0f) ? x : ((x < -20.0f) ? exp(x) : log(1.0f + exp(x)));
    float alpha = exp(-exp(aLogVal) * dt);
    float beta = 1.0f / (1.0f + exp(-bVal));

    uint32_t headDimVec4 = headDim / 4;
    device const float4* kVec4 = (device const float4*)(qkvVector + kBase);
    device const float4* qVec4 = (device const float4*)(qkvVector + qBase);
    float invSqrtHeadDim = rsqrt((float)headDim);

    float y_local[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t row_indices[4];
    uint32_t numLocalRows = 0;
    float localSumSq = 0.0f;

    for (uint32_t i = laneId; i < headDim; i += 32) {
        row_indices[numLocalRows] = i;
        uint32_t sRowBase = stateBase + (i * headDim);
        device const float4* inParentRowVec4 = (device const float4*)(inParentStateMatrix + sRowBase);
        device float4* outRowVec4 = (device float4*)(outNodeStateMatrix + sRowBase);

        float Sk_i = 0.0f;
        for (uint32_t j = 0; j < headDimVec4; j++) {
            Sk_i += dot(inParentRowVec4[j], kVec4[j]);
        }
        Sk_i *= alpha;

        float v_val = qkvVector[vBase + i];
        float delta_v_i = beta * (v_val - Sk_i);

        for (uint32_t j = 0; j < headDimVec4; j++) {
            outRowVec4[j] = (inParentRowVec4[j] * alpha) + (delta_v_i * kVec4[j]);
        }

        float y_i = 0.0f;
        for (uint32_t j = 0; j < headDimVec4; j++) {
            y_i += dot(outRowVec4[j], qVec4[j]);
        }
        y_i *= invSqrtHeadDim;

        y_local[numLocalRows] = y_i;
        localSumSq += y_i * y_i;
        numLocalRows++;
    }

    float headSumSq = simd_sum(localSumSq);
    float rms = rsqrt((headSumSq / (float)headDim) + eps);

    for (uint32_t r = 0; r < numLocalRows; r++) {
        uint32_t i = row_indices[r];
        float gamma = read_bf16_unaligned(normBuf + normOffset + ((uint64_t)i * 2));
        float yNorm = y_local[r] * rms * gamma;
        float z = zVector[zBase + i];
        float sig_z = 1.0f / (1.0f + exp(-z));
        outputVector[outBase + i] = yNorm * sig_z;
    }
}
/// MSL Kernel: Fused Rotary Position Embeddings (RoPE) for JetSpec Candidate Tree Nodes
/// Each node's sequence position is determined by its tree depth: effectivePos = tokenPos + nodeDepths[nodeIdx]
kernel void apply_rope_tree(
    device float* qkVector [[buffer(0)]],
    device const uint32_t* nodeDepths [[buffer(1)]],
    constant uint32_t& tokenPos [[buffer(2)]],
    constant uint32_t& numHeads [[buffer(3)]],
    constant uint32_t& headDim [[buffer(4)]],
    constant uint32_t& rotaryDim [[buffer(5)]],
    constant uint32_t& headStride [[buffer(6)]],
    constant float& ropeTheta [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint headIdx = pos.x;
    uint nodeIdx = pos.y;
    if (headIdx >= numHeads) return;

    uint32_t effectivePos = tokenPos + nodeDepths[nodeIdx];
    uint64_t headBase = (uint64_t)nodeIdx * ((uint64_t)numHeads * headStride) + ((uint64_t)headIdx * headStride);
    uint32_t halfRotary = rotaryDim / 2;

    for (uint32_t i = 0; i < halfRotary; i++) {
        float exponent = (2.0f * (float)i) / (float)rotaryDim;
        float freq = 1.0f / pow(ropeTheta, exponent);
        float angle = (float)effectivePos * freq;
        float cosVal = cos(angle);
        float sinVal = sin(angle);

        uint64_t idx0 = headBase + i;
        uint64_t idx1 = headBase + i + halfRotary;

        float v0 = qkVector[idx0];
        float v1 = qkVector[idx1];

        qkVector[idx0] = v0 * cosVal - v1 * sinVal;
        qkVector[idx1] = v0 * sinVal + v1 * cosVal;
    }
}

/// MSL Kernel: Compacts speculative KV cache slots by moving accepted candidate slot to permanent slot (FP32)
kernel void compact_kv_cache_slots_f32(
    device float* kCacheBuffer [[buffer(0)]],
    device float* vCacheBuffer [[buffer(1)]],
    constant uint32_t& srcSlot [[buffer(2)]],
    constant uint32_t& dstSlot [[buffer(3)]],
    constant uint32_t& kvStride [[buffer(4)]],
    uint elemIdx [[thread_position_in_grid]]
) {
    if (elemIdx >= kvStride) return;
    uint32_t srcOffset = (srcSlot * kvStride) + elemIdx;
    uint32_t dstOffset = (dstSlot * kvStride) + elemIdx;
    kCacheBuffer[dstOffset] = kCacheBuffer[srcOffset];
    vCacheBuffer[dstOffset] = vCacheBuffer[srcOffset];
}

/// MSL Kernel: Compacts speculative KV cache slots by moving accepted candidate slot to permanent slot (FP16)
kernel void compact_kv_cache_slots_f16(
    device half* kCacheBuffer [[buffer(0)]],
    device half* vCacheBuffer [[buffer(1)]],
    constant uint32_t& srcSlot [[buffer(2)]],
    constant uint32_t& dstSlot [[buffer(3)]],
    constant uint32_t& kvStride [[buffer(4)]],
    uint elemIdx [[thread_position_in_grid]]
) {
    if (elemIdx >= kvStride) return;
    uint32_t srcOffset = (srcSlot * kvStride) + elemIdx;
    uint32_t dstOffset = (dstSlot * kvStride) + elemIdx;
    kCacheBuffer[dstOffset] = kCacheBuffer[srcOffset];
    vCacheBuffer[dstOffset] = vCacheBuffer[srcOffset];
}

/// MSL Kernel: Batched cosine similarity / dot product between a query vector and a matrix of corpus vectors (FP32)
kernel void vector_cosine_similarity_fp32(
    device const float* queryVector [[buffer(0)]],     // [dim] (normalized)
    device const float* corpusVectors [[buffer(1)]],   // [numVectors * dim] (normalized)
    device float* outputScores [[buffer(2)]],          // [numVectors]
    constant uint32_t& dim [[buffer(3)]],
    constant uint32_t& numVectors [[buffer(4)]],
    uint vecIdx [[thread_position_in_grid]]
) {
    if (vecIdx >= numVectors) return;

    device const float* vec = corpusVectors + (uint64_t(vecIdx) * uint64_t(dim));
    float sum = 0.0f;
    uint32_t dim4 = dim / 4;
    device const float4* q4 = (device const float4*)queryVector;
    device const float4* v4 = (device const float4*)vec;

    for (uint32_t i = 0; i < dim4; i++) {
        sum += dot(q4[i], v4[i]);
    }
    for (uint32_t r = dim4 * 4; r < dim; r++) {
        sum += queryVector[r] * vec[r];
    }

    outputScores[vecIdx] = sum;
}

/// MSL Kernel: Stores MLA K [numHeads * qkHeadDim] and V [numHeads * vHeadDim] into KV-cache (FP32)
kernel void store_mla_kv_cache(
    device const float* kVector [[buffer(0)]],
    device const float* vVector [[buffer(1)]],
    device float* kCacheBuffer [[buffer(2)]],
    device float* vCacheBuffer [[buffer(3)]],
    constant uint32_t& tokenPos [[buffer(4)]],
    constant uint32_t& numHeads [[buffer(5)]],
    constant uint32_t& qkHeadDim [[buffer(6)]],
    constant uint32_t& vHeadDim [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint headIdx = pos.x;
    uint tokenIdx = pos.y;
    if (headIdx >= numHeads) return;

    uint32_t effectivePos = tokenPos + tokenIdx;
    uint32_t kHeadStride = numHeads * qkHeadDim;
    uint32_t vHeadStride = numHeads * vHeadDim;

    // Store K
    uint32_t kSrcBase = (tokenIdx * kHeadStride) + (headIdx * qkHeadDim);
    uint32_t kDstBase = (effectivePos * kHeadStride) + (headIdx * qkHeadDim);
    for (uint32_t d = 0; d < qkHeadDim; d++) {
        kCacheBuffer[kDstBase + d] = kVector[kSrcBase + d];
    }

    // Store V
    uint32_t vSrcBase = (tokenIdx * vHeadStride) + (headIdx * vHeadDim);
    uint32_t vDstBase = (effectivePos * vHeadStride) + (headIdx * vHeadDim);
    for (uint32_t d = 0; d < vHeadDim; d++) {
        vCacheBuffer[vDstBase + d] = vVector[vSrcBase + d];
    }
}

/// MSL Kernel: Stores Ling MLA K (128 nope + 64 rot = 192) and V (128) into KV-cache (FP16)
kernel void store_mla_kv_cache_f16(
    device const float* kvBVector [[buffer(0)]],       // [numHeads * 256]: 128 k_nope + 128 v per head
    device const float* kRotVector [[buffer(1)]],      // [64]: k_rot (shared for all heads)
    device half* kCacheBuffer [[buffer(2)]],           // [maxSeq * numHeads * 192]
    device half* vCacheBuffer [[buffer(3)]],           // [maxSeq * numHeads * 128]
    constant uint32_t& tokenPos [[buffer(4)]],
    constant uint32_t& numHeads [[buffer(5)]],         // 16
    uint2 pos [[thread_position_in_grid]]
) {
    uint headIdx = pos.x;
    uint tokenIdx = pos.y;
    if (headIdx >= numHeads) return;

    uint32_t effectivePos = tokenPos + tokenIdx;
    uint32_t kDstBase = (effectivePos * numHeads * 192) + (headIdx * 192);
    uint32_t vDstBase = (effectivePos * numHeads * 128) + (headIdx * 128);
    uint32_t kvBSrcBase = (tokenIdx * numHeads * 256) + (headIdx * 256);

    // 1. Copy 128 k_nope to kCacheBuffer
    for (uint32_t d = 0; d < 128; d++) {
        kCacheBuffer[kDstBase + d] = half(kvBVector[kvBSrcBase + d]);
    }
    // 2. Copy 64 k_rot to kCacheBuffer
    for (uint32_t d = 0; d < 64; d++) {
        kCacheBuffer[kDstBase + 128 + d] = half(kRotVector[d]);
    }
    // 3. Copy 128 v to vCacheBuffer
    for (uint32_t d = 0; d < 128; d++) {
        vCacheBuffer[vDstBase + d] = half(kvBVector[kvBSrcBase + 128 + d]);
    }
}

/// MSL Kernel: Multi-Head Latent Attention (MLA) Autoregressive Decoding with Online Softmax & Head Gating (FP32)
kernel void mla_attention_decode(
    device const float* qVector [[buffer(0)]],       // [numHeads * qkHeadDim]
    device const float* kCacheBuffer [[buffer(1)]],  // [maxSeq * numHeads * qkHeadDim]
    device const float* vCacheBuffer [[buffer(2)]],  // [maxSeq * numHeads * vHeadDim]
    device float* attnOutBuffer [[buffer(3)]],      // [numHeads * vHeadDim]
    device const float* gateVector [[buffer(4)]],    // optional gate [numHeads] or null
    constant uint32_t& seqLen [[buffer(5)]],
    constant uint32_t& numHeads [[buffer(6)]],       // 16
    constant uint32_t& qkHeadDim [[buffer(7)]],      // 192
    constant uint32_t& vHeadDim [[buffer(8)]],       // 128
    uint2 pos [[thread_position_in_grid]]
) {
    uint headIdx = pos.x;
    uint tokenIdx = pos.y;
    if (headIdx >= numHeads) return;

    uint32_t qBase = (tokenIdx * numHeads * qkHeadDim) + (headIdx * qkHeadDim);
    uint32_t kStride = numHeads * qkHeadDim;
    uint32_t vStride = numHeads * vHeadDim;
    uint32_t kHeadBase = headIdx * qkHeadDim;
    uint32_t vHeadBase = headIdx * vHeadDim;

    float invSqrtScale = rsqrt((float)qkHeadDim);

    // Online Softmax Accumulator
    float acc[128];
    for (uint32_t d = 0; d < vHeadDim && d < 128; d++) {
        acc[d] = 0.0f;
    }

    float m = -1e20f;
    float l = 0.0f;

    uint32_t currentSeqLen = (seqLen == 0) ? (tokenIdx + 1) : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + tokenIdx + 1) : seqLen);

    for (uint32_t tau = 0; tau < currentSeqLen; tau++) {
        uint32_t kBase = (tau * kStride) + kHeadBase;
        float dot_val = 0.0f;
        for (uint32_t d = 0; d < qkHeadDim; d++) {
            dot_val += qVector[qBase + d] * kCacheBuffer[kBase + d];
        }
        float score = dot_val * invSqrtScale;

        float m_prev = m;
        if (score > m) {
            m = score;
        }
        float exp_score = exp(score - m);
        float alpha = exp(m_prev - m);
        l = (l * alpha) + exp_score;

        uint32_t vBase = (tau * vStride) + vHeadBase;
        for (uint32_t d = 0; d < vHeadDim && d < 128; d++) {
            acc[d] = (acc[d] * alpha) + (exp_score * vCacheBuffer[vBase + d]);
        }
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float headGate = 1.0f;
    if (gateVector != nullptr) {
        float gVal = gateVector[headIdx];
        headGate = 1.0f / (1.0f + exp(-gVal));
    }

    uint32_t outBase = (tokenIdx * numHeads * vHeadDim) + (headIdx * vHeadDim);
    for (uint32_t d = 0; d < vHeadDim && d < 128; d++) {
        attnOutBuffer[outBase + d] = acc[d] * invL * headGate;
    }
}

/// MSL Kernel: Multi-Head Latent Attention (MLA) Autoregressive Decoding with Online Softmax & Head Gating (FP16)
kernel void mla_attention_decode_f16(
    device const float* qVector [[buffer(0)]],       // [numHeads * qkHeadDim]
    device const half* kCacheBuffer [[buffer(1)]],   // [maxSeq * numHeads * qkHeadDim]
    device const half* vCacheBuffer [[buffer(2)]],   // [maxSeq * numHeads * vHeadDim]
    device float* attnOutBuffer [[buffer(3)]],      // [numHeads * vHeadDim]
    device const float* gateVector [[buffer(4)]],    // optional gate [numHeads] or null
    constant uint32_t& seqLen [[buffer(5)]],
    constant uint32_t& numHeads [[buffer(6)]],       // 16
    constant uint32_t& qkHeadDim [[buffer(7)]],      // 192
    constant uint32_t& vHeadDim [[buffer(8)]],       // 128
    uint2 pos [[thread_position_in_grid]]
) {
    uint headIdx = pos.x;
    uint tokenIdx = pos.y;
    if (headIdx >= numHeads) return;

    uint32_t qBase = (tokenIdx * numHeads * qkHeadDim) + (headIdx * qkHeadDim);
    uint32_t kStride = numHeads * qkHeadDim;
    uint32_t vStride = numHeads * vHeadDim;
    uint32_t kHeadBase = headIdx * qkHeadDim;
    uint32_t vHeadBase = headIdx * vHeadDim;

    float invSqrtScale = rsqrt((float)qkHeadDim);

    // Online Softmax Accumulator
    float acc[128];
    for (uint32_t d = 0; d < vHeadDim && d < 128; d++) {
        acc[d] = 0.0f;
    }

    float m = -1e20f;
    float l = 0.0f;

    uint32_t currentSeqLen = (seqLen == 0) ? (tokenIdx + 1) : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + tokenIdx + 1) : seqLen);

    for (uint32_t tau = 0; tau < currentSeqLen; tau++) {
        uint32_t kBase = (tau * kStride) + kHeadBase;
        float dot_val = 0.0f;
        for (uint32_t d = 0; d < qkHeadDim; d++) {
            dot_val += qVector[qBase + d] * float(kCacheBuffer[kBase + d]);
        }
        float score = dot_val * invSqrtScale;

        float m_prev = m;
        if (score > m) {
            m = score;
        }
        float exp_score = exp(score - m);
        float alpha = exp(m_prev - m);
        l = (l * alpha) + exp_score;

        uint32_t vBase = (tau * vStride) + vHeadBase;
        for (uint32_t d = 0; d < vHeadDim && d < 128; d++) {
            acc[d] = (acc[d] * alpha) + (exp_score * float(vCacheBuffer[vBase + d]));
        }
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float headGate = 1.0f;
    if (gateVector != nullptr) {
        float gVal = gateVector[headIdx];
        headGate = 1.0f / (1.0f + exp(-gVal));
    }

    uint32_t outBase = (tokenIdx * numHeads * vHeadDim) + (headIdx * vHeadDim);
    for (uint32_t d = 0; d < vHeadDim && d < 128; d++) {
        attnOutBuffer[outBase + d] = acc[d] * invL * headGate;
    }
}


/// MSL Kernel: Fused FP8 MoE gate+up projections for ALL active routed experts in ONE
/// dispatch. Grid: (intermediateDim, topK) threadgroups x 32 threads. `slotList[rank]`
/// gives the staging slot (slot * expertSize layout) of the rank-th routed expert, so
/// prediction-hit slot ordering is handled explicitly. Dense intermediate output at
/// rank * intermediateDim.
kernel void fp8_moe_gate_up_fused(
    device const uchar* staging [[buffer(0)]],
    device const float* inputVector [[buffer(1)]],
    device float* intermediateOutput [[buffer(2)]],
    device const uint32_t* slotList [[buffer(3)]],
    constant uint64_t& expertSize [[buffer(4)]],
    constant uint64_t& gateScaleOffset [[buffer(5)]],
    constant uint64_t& upWeightOffset [[buffer(6)]],
    constant uint64_t& upScaleOffset [[buffer(7)]],
    constant uint32_t& hiddenDim [[buffer(8)]],
    constant uint32_t& intermediateDim [[buffer(9)]],
    constant uint32_t& topK [[buffer(10)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint r = tgPos.x;
    uint rank = tgPos.y;
    if (r >= intermediateDim || rank >= topK) return;

    uint64_t base = (uint64_t)slotList[rank] * expertSize;
    float gateScale = bf16_to_fp32(((device const ushort*)(staging + base + gateScaleOffset))[r]);
    float upScale   = bf16_to_fp32(((device const ushort*)(staging + base + upScaleOffset))[r]);

    device const uchar* gRow = staging + base + ((uint64_t)r * hiddenDim);
    device const uchar* uRow = staging + base + upWeightOffset + ((uint64_t)r * hiddenDim);
    device const float* inPtr = inputVector;

    float gate_dot = 0.0f;
    float up_dot   = 0.0f;

    for (uint32_t baseD = laneId * 8; baseD < hiddenDim; baseD += 32 * 8) {
        uchar4 g4_0 = *(device const uchar4*)(gRow + baseD);
        uchar4 g4_1 = *(device const uchar4*)(gRow + baseD + 4);
        uchar4 u4_0 = *(device const uchar4*)(uRow + baseD);
        uchar4 u4_1 = *(device const uchar4*)(uRow + baseD + 4);
        float4 in4_0 = *(device const float4*)(inPtr + baseD);
        float4 in4_1 = *(device const float4*)(inPtr + baseD + 4);

        gate_dot += (unpack_e4m3(g4_0.x) * in4_0.x) + (unpack_e4m3(g4_0.y) * in4_0.y) +
                    (unpack_e4m3(g4_1.x) * in4_1.x) + (unpack_e4m3(g4_1.y) * in4_1.y) +
                    (unpack_e4m3(g4_0.z) * in4_0.z) + (unpack_e4m3(g4_0.w) * in4_0.w) +
                    (unpack_e4m3(g4_1.z) * in4_1.z) + (unpack_e4m3(g4_1.w) * in4_1.w);

        up_dot   += (unpack_e4m3(u4_0.x) * in4_0.x) + (unpack_e4m3(u4_0.y) * in4_0.y) +
                    (unpack_e4m3(u4_1.x) * in4_1.x) + (unpack_e4m3(u4_1.y) * in4_1.y) +
                    (unpack_e4m3(u4_0.z) * in4_0.z) + (unpack_e4m3(u4_0.w) * in4_0.w) +
                    (unpack_e4m3(u4_1.z) * in4_1.z) + (unpack_e4m3(u4_1.w) * in4_1.w);
    }

    gate_dot = simd_sum(gate_dot);
    up_dot   = simd_sum(up_dot);

    if (laneId == 0) {
        float finalGate = gate_dot * gateScale;
        float finalUp   = up_dot * upScale;
        float silu_gate = finalGate / (1.0f + exp(-finalGate));
        intermediateOutput[((uint64_t)rank * intermediateDim) + r] = silu_gate * finalUp;
    }
}

/// MSL Kernel: Fused FP8 down-projection for ALL active routed experts in ONE dispatch.
/// Grid: (hiddenDim, topK) threadgroups x 32 threads. Reads dense per-rank intermediate
/// activations (written by fp8_moe_gate_up_fused), applies slotWeights[rank], and reads
/// the staged weights via slotList[rank].
kernel void fp8_moe_down_fused(
    device const uchar* staging [[buffer(0)]],
    device const float* intermediateVector [[buffer(1)]],
    device float* outputAccumulator [[buffer(2)]],
    device const float* slotRoutingWeights [[buffer(3)]],
    device const uint32_t* slotList [[buffer(4)]],
    constant uint64_t& expertSize [[buffer(5)]],
    constant uint64_t& downWeightOffset [[buffer(6)]],
    constant uint64_t& downScaleOffset [[buffer(7)]],
    constant uint32_t& intermediateDim [[buffer(8)]],
    constant uint32_t& hiddenDim [[buffer(9)]],
    constant uint32_t& topK [[buffer(10)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint d = tgPos.x;
    uint rank = tgPos.y;
    if (d >= hiddenDim || rank >= topK) return;

    uint64_t base = (uint64_t)slotList[rank] * expertSize;
    float downScale = bf16_to_fp32(((device const ushort*)(staging + base + downScaleOffset))[d]);
    device const uchar* dRow = staging + base + downWeightOffset + ((uint64_t)d * intermediateDim);
    device const float* interPtr = intermediateVector + ((uint64_t)rank * intermediateDim);

    float down_dot = 0.0f;
    for (uint32_t baseI = laneId * 8; baseI < intermediateDim; baseI += 32 * 8) {
        uchar4 d4_0 = *(device const uchar4*)(dRow + baseI);
        uchar4 d4_1 = *(device const uchar4*)(dRow + baseI + 4);
        float4 in4_0 = *(device const float4*)(interPtr + baseI);
        float4 in4_1 = *(device const float4*)(interPtr + baseI + 4);

        down_dot += (unpack_e4m3(d4_0.x) * in4_0.x) + (unpack_e4m3(d4_0.y) * in4_0.y) +
                    (unpack_e4m3(d4_1.x) * in4_1.x) + (unpack_e4m3(d4_1.y) * in4_1.y) +
                    (unpack_e4m3(d4_0.z) * in4_0.z) + (unpack_e4m3(d4_0.w) * in4_0.w) +
                    (unpack_e4m3(d4_1.z) * in4_1.z) + (unpack_e4m3(d4_1.w) * in4_1.w);
    }

    down_dot = simd_sum(down_dot);

    if (laneId == 0) {
        outputAccumulator[d] += slotRoutingWeights[rank] * (down_dot * downScale);
    }
}

/// MSL Kernel: Chunked GQA Autoregressive Decoding with Headwise Sigmoid Output Gate
/// (FP16 KV-Cache). Flash-decoding split-K: grid (numQHeads, numChunks); each thread
/// runs an online-softmax partial over its KV chunk and writes (m, l, acc) partials.
/// A follow-up combine kernel merges the partials and applies the gate.
kernel void gqa_attention_decode_headgate_f16_chunked(
    device const float* qVector [[buffer(0)]],
    device const half* kCacheBuffer [[buffer(1)]],
    device const half* vCacheBuffer [[buffer(2)]],
    device float* partialM [[buffer(3)]],     // [numQHeads * numChunks]
    device float* partialL [[buffer(4)]],     // [numQHeads * numChunks]
    device float* partialAcc [[buffer(5)]],   // [numQHeads * numChunks * headDim]
    constant uint32_t& seqLen [[buffer(6)]],
    constant uint32_t& numQHeads [[buffer(7)]],
    constant uint32_t& numKvHeads [[buffer(8)]],
    constant uint32_t& headDim [[buffer(9)]],
    constant uint32_t& slidingWindow [[buffer(10)]],
    constant uint32_t& chunkSize [[buffer(11)]],
    uint2 pos [[thread_position_in_grid]],
    uint2 gridDim [[threadgroups_per_grid]]
) {
    uint qHeadIdx = pos.x;
    uint chunkIdx = pos.y;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;

    uint32_t qHeadBase = (qHeadIdx * headDim);
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    float invSqrtHeadDim = rsqrt((float)headDim);

    float4 acc[64];
    uint32_t headDimVec = headDim / 4;
    for (uint32_t d = 0; d < headDimVec; d++) {
        acc[d] = float4(0.0f);
    }

    float m = -1e20f;
    float l = 0.0f;

    device const float4* qHeadVec = (device const float4*)(qVector + qHeadBase);
    uint32_t currentSeqLen = (seqLen == 0) ? 1 : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + 1) : seqLen);
    uint32_t windowStart = (slidingWindow > 0 && currentSeqLen > slidingWindow) ? (currentSeqLen - slidingWindow) : 0;

    uint32_t chunkStart = windowStart + chunkIdx * chunkSize;
    uint32_t chunkEnd = min(chunkStart + chunkSize, currentSeqLen);

    for (uint32_t tau = chunkStart; tau < chunkEnd; tau++) {
        uint32_t kBase = (tau * kvStride) + kvHeadBase;
        device const half4* kVec = (device const half4*)(kCacheBuffer + kBase);

        float dot_val = 0.0f;
        for (uint32_t d = 0; d < headDimVec; d++) {
            dot_val += dot(qHeadVec[d], float4(kVec[d]));
        }
        float score = dot_val * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (tau * kvStride) + kvHeadBase;
        device const half4* vVec = (device const half4*)(vCacheBuffer + vBase);
        for (uint32_t d = 0; d < headDimVec; d++) {
            acc[d] = (acc[d] * alpha) + (beta * float4(vVec[d]));
        }
    }

    uint32_t partIdx = (qHeadIdx * gridDim.y) + chunkIdx;
    partialM[partIdx] = m;
    partialL[partIdx] = l;
    device float4* accOut = (device float4*)(partialAcc + (((uint64_t)partIdx * headDim)));
    for (uint32_t d = 0; d < headDimVec; d++) {
        accOut[d] = acc[d];
    }
}

/// MSL Kernel: Combine pass for the chunked GQA decode — merges per-chunk online-softmax
/// partials (log-sum-exp merge), applies the per-head sigmoid gate, writes attnOut.
/// Grid: (numQHeads) x 1 thread each; each thread merges its head's full chunk list.
kernel void gqa_attention_decode_headgate_f16_chunked_combine(
    device const float* partialM [[buffer(0)]],
    device const float* partialL [[buffer(1)]],
    device const float* partialAcc [[buffer(2)]],
    device float* attnOutBuffer [[buffer(3)]],
    device const float* gateVector [[buffer(4)]],
    constant uint32_t& numChunks [[buffer(5)]],
    constant uint32_t& numQHeads [[buffer(6)]],
    constant uint32_t& headDim [[buffer(7)]],
    uint pos [[thread_position_in_grid]]
) {
    uint qHeadIdx = pos;
    if (qHeadIdx >= numQHeads) return;

    float M = -1e20f;
    for (uint32_t c = 0; c < numChunks; c++) {
        float m = partialM[(qHeadIdx * numChunks) + c];
        if (m > M) M = m;
    }

    float4 acc[64];
    uint32_t headDimVec = headDim / 4;
    for (uint32_t d = 0; d < headDimVec; d++) {
        acc[d] = float4(0.0f);
    }
    float L = 0.0f;
    for (uint32_t c = 0; c < numChunks; c++) {
        uint32_t partIdx = (qHeadIdx * numChunks) + c;
        float w = (partialL[partIdx] > 0.0f) ? exp(partialM[partIdx] - M) : 0.0f;
        L += partialL[partIdx] * w;
        device const float4* accIn = (device const float4*)(partialAcc + (((uint64_t)partIdx * headDim)));
        for (uint32_t d = 0; d < headDimVec; d++) {
            acc[d] += accIn[d] * w;
        }
    }

    float invL = (L > 0.0f) ? (1.0f / L) : 0.0f;
    float gateLogit = gateVector[qHeadIdx];
    float sigGate = 1.0f / (1.0f + exp(-gateLogit));
    device float4* outVec = (device float4*)(attnOutBuffer + (qHeadIdx * headDim));

    for (uint32_t d = 0; d < headDimVec; d++) {
        outVec[d] = acc[d] * invL * sigGate;
    }
}

/// MSL Kernel: Chunked GQA decode with FUSED Q+Gate vector (FP16 KV). Flash-decoding
/// split-K variant of gqa_attention_decode_fused_f16: grid (numQHeads, numChunks),
/// each thread computes an online-softmax partial over its KV chunk and writes
/// (m, l, acc) partials. The combine kernel merges partials and applies the
/// elementwise sigmoid gate from the fused Q+Gate layout.
kernel void gqa_attention_decode_fused_f16_chunked(
    device const float* qGateVector [[buffer(0)]], // [numQHeads * (headDim*2)] = Q|Gate per head
    device const half* kCacheBuffer [[buffer(1)]],
    device const half* vCacheBuffer [[buffer(2)]],
    device float* partialM [[buffer(3)]],
    device float* partialL [[buffer(4)]],
    device float* partialAcc [[buffer(5)]],
    constant uint32_t& seqLen [[buffer(6)]],
    constant uint32_t& numQHeads [[buffer(7)]],
    constant uint32_t& numKvHeads [[buffer(8)]],
    constant uint32_t& headDim [[buffer(9)]],
    constant uint32_t& chunkSize [[buffer(10)]],
    uint2 pos [[thread_position_in_grid]],
    uint2 gridDim [[threadgroups_per_grid]]
) {
    uint qHeadIdx = pos.x;
    uint chunkIdx = pos.y;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;

    uint32_t qStride = headDim * 2;
    uint32_t qHeadBase = (qHeadIdx * qStride);
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    float invSqrtHeadDim = rsqrt((float)headDim);

    float4 acc[64];
    uint32_t headDimVec = headDim / 4;
    for (uint32_t d = 0; d < headDimVec; d++) {
        acc[d] = float4(0.0f);
    }

    float m = -1e20f;
    float l = 0.0f;

    device const float4* qHeadVec = (device const float4*)(qGateVector + qHeadBase);
    uint32_t currentSeqLen = (seqLen == 0) ? 1 : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + 1) : seqLen);

    uint32_t chunkStart = chunkIdx * chunkSize;
    uint32_t chunkEnd = min(chunkStart + chunkSize, currentSeqLen);

    for (uint32_t tau = chunkStart; tau < chunkEnd; tau++) {
        uint32_t kBase = (tau * kvStride) + kvHeadBase;
        device const half4* kVec = (device const half4*)(kCacheBuffer + kBase);

        float dot_val = 0.0f;
        for (uint32_t d = 0; d < headDimVec; d++) {
            dot_val += dot(qHeadVec[d], float4(kVec[d]));
        }
        float score = dot_val * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (tau * kvStride) + kvHeadBase;
        device const half4* vVec = (device const half4*)(vCacheBuffer + vBase);
        for (uint32_t d = 0; d < headDimVec; d++) {
            acc[d] = (acc[d] * alpha) + (beta * float4(vVec[d]));
        }
    }

    uint32_t partIdx = (qHeadIdx * gridDim.y) + chunkIdx;
    partialM[partIdx] = m;
    partialL[partIdx] = l;
    device float4* accOut = (device float4*)(partialAcc + (((uint64_t)partIdx * headDim)));
    for (uint32_t d = 0; d < headDimVec; d++) {
        accOut[d] = acc[d];
    }
}

/// MSL Kernel: Combine pass for the chunked fused-Q+Gate GQA decode. Grid:
/// (numQHeads) x 1 thread. Merges per-chunk partials (log-sum-exp merge), applies the
/// elementwise sigmoid gate from the fused layout, writes attnOut.
kernel void gqa_attention_decode_fused_f16_chunked_combine(
    device const float* partialM [[buffer(0)]],
    device const float* partialL [[buffer(1)]],
    device const float* partialAcc [[buffer(2)]],
    device float* attnOutBuffer [[buffer(3)]],
    device const float* qGateVector [[buffer(4)]],
    constant uint32_t& numChunks [[buffer(5)]],
    constant uint32_t& numQHeads [[buffer(6)]],
    constant uint32_t& headDim [[buffer(7)]],
    uint pos [[thread_position_in_grid]]
) {
    uint qHeadIdx = pos;
    if (qHeadIdx >= numQHeads) return;

    uint32_t qStride = headDim * 2;
    uint32_t gateBase = (qHeadIdx * qStride) + headDim;

    float M = -1e20f;
    for (uint32_t c = 0; c < numChunks; c++) {
        float m = partialM[(qHeadIdx * numChunks) + c];
        if (m > M) M = m;
    }

    float4 acc[64];
    uint32_t headDimVec = headDim / 4;
    for (uint32_t d = 0; d < headDimVec; d++) {
        acc[d] = float4(0.0f);
    }
    float L = 0.0f;
    for (uint32_t c = 0; c < numChunks; c++) {
        uint32_t partIdx = (qHeadIdx * numChunks) + c;
        float w = (partialL[partIdx] > 0.0f) ? exp(partialM[partIdx] - M) : 0.0f;
        L += partialL[partIdx] * w;
        device const float4* accIn = (device const float4*)(partialAcc + (((uint64_t)partIdx * headDim)));
        for (uint32_t d = 0; d < headDimVec; d++) {
            acc[d] += accIn[d] * w;
        }
    }

    float invL = (L > 0.0f) ? (1.0f / L) : 0.0f;
    device float4* outVec = (device float4*)(attnOutBuffer + (qHeadIdx * headDim));

    for (uint32_t d = 0; d < headDim; d++) {
        uint32_t vecIdx = d / 4;
        uint32_t compIdx = d % 4;
        float ctx = acc[vecIdx][compIdx] * invL;
        float g = qGateVector[gateBase + d];
        float sig_g = 1.0f / (1.0f + exp(-g));
        if (d % 4 == compIdx) {
            outVec[vecIdx][compIdx] = ctx * sig_g;
        }
    }
}

/// MSL Kernel: Multi-row chunked (flash-decoding) fused Q+Gate GQA for PREFILL.
/// 3D grid (numQHeads, numChunks, rows): each (head, chunk, row) computes an
/// online-softmax partial over its KV chunk with a per-row causal limit
/// ((seqLen & 0x7FFFFFFF) + row + 1), mirroring gqa_attention_decode_fused_f16's
/// per-token semantics. Partials are laid out row-major so the combine kernel can
/// merge them per (row, head).
kernel void gqa_attention_decode_fused_f16_chunked_rows(
    device const float* qGateVector [[buffer(0)]], // [rows * numQHeads * (headDim*2)] = Q|Gate per head
    device const half* kCacheBuffer [[buffer(1)]],
    device const half* vCacheBuffer [[buffer(2)]],
    device float* partialM [[buffer(3)]],
    device float* partialL [[buffer(4)]],
    device float* partialAcc [[buffer(5)]],
    constant uint32_t& seqLen [[buffer(6)]],
    constant uint32_t& numQHeads [[buffer(7)]],
    constant uint32_t& numKvHeads [[buffer(8)]],
    constant uint32_t& headDim [[buffer(9)]],
    constant uint32_t& chunkSize [[buffer(10)]],
    uint3 pos [[thread_position_in_grid]],
    uint3 gridDim [[threadgroups_per_grid]]
) {
    uint qHeadIdx = pos.x;
    uint chunkIdx = pos.y;
    uint rowIdx = pos.z;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;

    uint32_t qStride = headDim * 2;
    uint64_t qHeadBase = ((uint64_t)rowIdx * numQHeads + qHeadIdx) * (uint64_t)qStride;
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    float invSqrtHeadDim = rsqrt((float)headDim);

    float4 acc[64];
    uint32_t headDimVec = headDim / 4;
    for (uint32_t d = 0; d < headDimVec; d++) {
        acc[d] = float4(0.0f);
    }

    float m = -1e20f;
    float l = 0.0f;

    device const float4* qHeadVec = (device const float4*)(qGateVector + qHeadBase);
    uint32_t currentSeqLen = (seqLen == 0) ? (rowIdx + 1) : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + rowIdx + 1) : seqLen);

    uint32_t chunkStart = chunkIdx * chunkSize;
    uint32_t chunkEnd = min(chunkStart + chunkSize, currentSeqLen);

    for (uint32_t tau = chunkStart; tau < chunkEnd; tau++) {
        uint32_t kBase = (tau * kvStride) + kvHeadBase;
        device const half4* kVec = (device const half4*)(kCacheBuffer + kBase);

        float dot_val = 0.0f;
        for (uint32_t d = 0; d < headDimVec; d++) {
            dot_val += dot(qHeadVec[d], float4(kVec[d]));
        }
        float score = dot_val * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }

        float alpha = exp(m_prev - m);
        float beta = exp(score - m);

        l = (l * alpha) + beta;

        uint32_t vBase = (tau * kvStride) + kvHeadBase;
        device const half4* vVec = (device const half4*)(vCacheBuffer + vBase);
        for (uint32_t d = 0; d < headDimVec; d++) {
            acc[d] = (acc[d] * alpha) + (beta * float4(vVec[d]));
        }
    }

    uint32_t partIdx = (uint32_t)(((uint64_t)rowIdx * numQHeads + qHeadIdx) * (uint64_t)gridDim.y + chunkIdx);
    partialM[partIdx] = m;
    partialL[partIdx] = l;
    device float4* accOut = (device float4*)(partialAcc + (((uint64_t)partIdx * headDim)));
    for (uint32_t d = 0; d < headDimVec; d++) {
        accOut[d] = acc[d];
    }
}

/// MSL Kernel: Combine pass for the multi-row chunked fused Q+Gate GQA (PREFILL).
/// 2D grid (numQHeads, rows). Merges per-chunk partials with log-sum-exp weights,
/// applies the elementwise sigmoid gate from the fused layout, writes attnOut.
kernel void gqa_attention_decode_fused_f16_chunked_rows_combine(
    device const float* partialM [[buffer(0)]],
    device const float* partialL [[buffer(1)]],
    device const float* partialAcc [[buffer(2)]],
    device float* attnOutBuffer [[buffer(3)]],
    device const float* qGateVector [[buffer(4)]],
    constant uint32_t& numChunks [[buffer(5)]],
    constant uint32_t& numQHeads [[buffer(6)]],
    constant uint32_t& headDim [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint qHeadIdx = pos.x;
    uint rowIdx = pos.y;
    if (qHeadIdx >= numQHeads) return;

    uint32_t qStride = headDim * 2;
    uint64_t headSlot = ((uint64_t)rowIdx * numQHeads) + qHeadIdx;
    uint32_t gateBase = (uint32_t)(headSlot * (uint64_t)qStride) + headDim;

    float M = -1e20f;
    for (uint32_t c = 0; c < numChunks; c++) {
        float m = partialM[(uint32_t)(headSlot * (uint64_t)numChunks) + c];
        if (m > M) M = m;
    }

    float4 acc[64];
    uint32_t headDimVec = headDim / 4;
    for (uint32_t d = 0; d < headDimVec; d++) {
        acc[d] = float4(0.0f);
    }
    float L = 0.0f;
    for (uint32_t c = 0; c < numChunks; c++) {
        uint32_t partIdx = (uint32_t)(headSlot * (uint64_t)numChunks) + c;
        float w = (partialL[partIdx] > 0.0f) ? exp(partialM[partIdx] - M) : 0.0f;
        L += partialL[partIdx] * w;
        device const float4* accIn = (device const float4*)(partialAcc + (((uint64_t)partIdx * headDim)));
        for (uint32_t d = 0; d < headDimVec; d++) {
            acc[d] += accIn[d] * w;
        }
    }

    float invL = (L > 0.0f) ? (1.0f / L) : 0.0f;
    device float4* outVec = (device float4*)(attnOutBuffer + (headSlot * (uint64_t)headDim));

    for (uint32_t d = 0; d < headDim; d++) {
        uint32_t vecIdx = d / 4;
        uint32_t compIdx = d % 4;
        float ctx = acc[vecIdx][compIdx] * invL;
        float g = qGateVector[(uint64_t)headSlot * qStride + headDim + d];
        float sig_g = 1.0f / (1.0f + exp(-g));
        outVec[vecIdx][compIdx] = ctx * sig_g;
    }
}

/// MSL Kernel: Weight-stationary batched BF16 GEMV (FIX #9). One threadgroup per
/// (output row, 16-token block): the weight row is read ONCE per threadgroup, so
/// total weight traffic scales with ceil(P/16) instead of P. Numerically identical
/// to bf16_gemv_simd (verified T18b, rel <= 4e-4 under float32 reordering); use
/// for prefill batches (P > 1). bf16_gemv_simd remains the P == 1 decode path.
kernel void bf16_gemv_batched(
    device const ushort* rawWeightBuffer [[buffer(0)]],
    device const float* inputBatched [[buffer(1)]],
    device float* outputBatched [[buffer(2)]],
    constant uint64_t& weightOffset [[buffer(3)]],
    constant uint32_t& inDim [[buffer(4)]],
    constant uint32_t& outDim [[buffer(5)]],
    constant uint32_t& batch [[buffer(6)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint o = tgPos.x;
    uint t0 = tgPos.y * 16;
    if (o >= outDim) return;
    device const ushort* w4 = rawWeightBuffer + (weightOffset / 2) + ((uint64_t)o * inDim);
    float acc[16];
    for (uint t = 0; t < 16; t++) acc[t] = 0.0f;
    uint32_t numChunks = inDim / 8;
    for (uint32_t c = laneId; c < numChunks; c += 32) {
        ushort4 wLoRaw = load_ushort4_unaligned(w4 + c * 8 + 0);
        ushort4 wHiRaw = load_ushort4_unaligned(w4 + c * 8 + 4);
        float4 wLo = float4(bf16_to_fp32(wLoRaw.x), bf16_to_fp32(wLoRaw.y), bf16_to_fp32(wLoRaw.z), bf16_to_fp32(wLoRaw.w));
        float4 wHi = float4(bf16_to_fp32(wHiRaw.x), bf16_to_fp32(wHiRaw.y), bf16_to_fp32(wHiRaw.z), bf16_to_fp32(wHiRaw.w));
        for (uint t = 0; t < 16; t++) {
            device const float4* in4 = (device const float4*)(inputBatched + ((uint64_t)(t0 + t) * inDim));
            float4 in_lo = in4[c * 2 + 0];
            float4 in_hi = in4[c * 2 + 1];
            acc[t] += dot(wLo, in_lo) + dot(wHi, in_hi);
        }
    }
    float s0 = simd_sum(acc[0]);
    float s1 = simd_sum(acc[1]);
    float s2 = simd_sum(acc[2]);
    float s3 = simd_sum(acc[3]);
    float s4 = simd_sum(acc[4]);
    float s5 = simd_sum(acc[5]);
    float s6 = simd_sum(acc[6]);
    float s7 = simd_sum(acc[7]);
    float s8 = simd_sum(acc[8]);
    float s9 = simd_sum(acc[9]);
    float s10 = simd_sum(acc[10]);
    float s11 = simd_sum(acc[11]);
    float s12 = simd_sum(acc[12]);
    float s13 = simd_sum(acc[13]);
    float s14 = simd_sum(acc[14]);
    float s15 = simd_sum(acc[15]);
    if (laneId == 0) {
        if (t0 + 0 < batch) outputBatched[(uint64_t)(t0 + 0) * outDim + o] = s0;
        if (t0 + 1 < batch) outputBatched[(uint64_t)(t0 + 1) * outDim + o] = s1;
        if (t0 + 2 < batch) outputBatched[(uint64_t)(t0 + 2) * outDim + o] = s2;
        if (t0 + 3 < batch) outputBatched[(uint64_t)(t0 + 3) * outDim + o] = s3;
        if (t0 + 4 < batch) outputBatched[(uint64_t)(t0 + 4) * outDim + o] = s4;
        if (t0 + 5 < batch) outputBatched[(uint64_t)(t0 + 5) * outDim + o] = s5;
        if (t0 + 6 < batch) outputBatched[(uint64_t)(t0 + 6) * outDim + o] = s6;
        if (t0 + 7 < batch) outputBatched[(uint64_t)(t0 + 7) * outDim + o] = s7;
        if (t0 + 8 < batch) outputBatched[(uint64_t)(t0 + 8) * outDim + o] = s8;
        if (t0 + 9 < batch) outputBatched[(uint64_t)(t0 + 9) * outDim + o] = s9;
        if (t0 + 10 < batch) outputBatched[(uint64_t)(t0 + 10) * outDim + o] = s10;
        if (t0 + 11 < batch) outputBatched[(uint64_t)(t0 + 11) * outDim + o] = s11;
        if (t0 + 12 < batch) outputBatched[(uint64_t)(t0 + 12) * outDim + o] = s12;
        if (t0 + 13 < batch) outputBatched[(uint64_t)(t0 + 13) * outDim + o] = s13;
        if (t0 + 14 < batch) outputBatched[(uint64_t)(t0 + 14) * outDim + o] = s14;
        if (t0 + 15 < batch) outputBatched[(uint64_t)(t0 + 15) * outDim + o] = s15;
    }
}

/// MSL Kernel: Weight-stationary batched FP8 GEMV (FIX #9b). One threadgroup per
/// (output row, 16-token block): the weight row is read ONCE per threadgroup and
/// dequantized once per chunk, so weight traffic scales with ceil(P/16) instead
/// of P. Numerically identical to fp8_gemv_simd (float32 reordering only); use
/// for prefill batches (P > 1). fp8_gemv_simd remains the P == 1 decode path.
kernel void fp8_gemv_batched(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const float* inputBatched [[buffer(1)]],
    device float* outputBatched [[buffer(2)]],
    device const ushort* rawScaleBuffer [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    constant uint32_t& batch [[buffer(8)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint o = tgPos.x;
    uint t0 = tgPos.y * 16;
    if (o >= outDim) return;

    float rowScale = bf16_to_fp32(rawScaleBuffer[(scaleOffset / 2) + o]);
    device const uchar* rPtr = rawWeightBuffer + weightOffset + ((uint64_t)o * inDim);

    float acc[16];
    for (uint t = 0; t < 16; t++) acc[t] = 0.0f;
    uint32_t num8 = inDim / 8;

    for (uint32_t c = laneId; c < num8; c += 32) {
        uint32_t base = c * 8;
        uchar4 w4_0 = *(device const uchar4*)(rPtr + base);
        uchar4 w4_1 = *(device const uchar4*)(rPtr + base + 4);
        float4 wA = float4(unpack_e4m3(w4_0.x), unpack_e4m3(w4_0.y), unpack_e4m3(w4_0.z), unpack_e4m3(w4_0.w));
        float4 wB = float4(unpack_e4m3(w4_1.x), unpack_e4m3(w4_1.y), unpack_e4m3(w4_1.z), unpack_e4m3(w4_1.w));
        for (uint t = 0; t < 16; t++) {
            device const float4* in4 = (device const float4*)(inputBatched + ((uint64_t)(t0 + t) * inDim));
            float4 in_lo = in4[c * 2 + 0];
            float4 in_hi = in4[c * 2 + 1];
            acc[t] += dot(wA, in_lo) + dot(wB, in_hi);
        }
    }

    float s0 = simd_sum(acc[0]);
    float s1 = simd_sum(acc[1]);
    float s2 = simd_sum(acc[2]);
    float s3 = simd_sum(acc[3]);
    float s4 = simd_sum(acc[4]);
    float s5 = simd_sum(acc[5]);
    float s6 = simd_sum(acc[6]);
    float s7 = simd_sum(acc[7]);
    float s8 = simd_sum(acc[8]);
    float s9 = simd_sum(acc[9]);
    float s10 = simd_sum(acc[10]);
    float s11 = simd_sum(acc[11]);
    float s12 = simd_sum(acc[12]);
    float s13 = simd_sum(acc[13]);
    float s14 = simd_sum(acc[14]);
    float s15 = simd_sum(acc[15]);
    if (laneId == 0) {
        if (t0 + 0 < batch) outputBatched[(uint64_t)(t0 + 0) * outDim + o] = s0 * rowScale;
        if (t0 + 1 < batch) outputBatched[(uint64_t)(t0 + 1) * outDim + o] = s1 * rowScale;
        if (t0 + 2 < batch) outputBatched[(uint64_t)(t0 + 2) * outDim + o] = s2 * rowScale;
        if (t0 + 3 < batch) outputBatched[(uint64_t)(t0 + 3) * outDim + o] = s3 * rowScale;
        if (t0 + 4 < batch) outputBatched[(uint64_t)(t0 + 4) * outDim + o] = s4 * rowScale;
        if (t0 + 5 < batch) outputBatched[(uint64_t)(t0 + 5) * outDim + o] = s5 * rowScale;
        if (t0 + 6 < batch) outputBatched[(uint64_t)(t0 + 6) * outDim + o] = s6 * rowScale;
        if (t0 + 7 < batch) outputBatched[(uint64_t)(t0 + 7) * outDim + o] = s7 * rowScale;
        if (t0 + 8 < batch) outputBatched[(uint64_t)(t0 + 8) * outDim + o] = s8 * rowScale;
        if (t0 + 9 < batch) outputBatched[(uint64_t)(t0 + 9) * outDim + o] = s9 * rowScale;
        if (t0 + 10 < batch) outputBatched[(uint64_t)(t0 + 10) * outDim + o] = s10 * rowScale;
        if (t0 + 11 < batch) outputBatched[(uint64_t)(t0 + 11) * outDim + o] = s11 * rowScale;
        if (t0 + 12 < batch) outputBatched[(uint64_t)(t0 + 12) * outDim + o] = s12 * rowScale;
        if (t0 + 13 < batch) outputBatched[(uint64_t)(t0 + 13) * outDim + o] = s13 * rowScale;
        if (t0 + 14 < batch) outputBatched[(uint64_t)(t0 + 14) * outDim + o] = s14 * rowScale;
        if (t0 + 15 < batch) outputBatched[(uint64_t)(t0 + 15) * outDim + o] = s15 * rowScale;
    }
}

// =============================================================================
// MARK: - Gemma 4 Hybrid-Attention MoE Support Kernels
// =============================================================================

/// RMSNorm without a learned scale (Gemma 4 v_norm / router.norm). Batched grid (P,1,1).
kernel void rmsnorm_no_scale_bf16(
    device const float* inVector [[buffer(0)]],
    device float* outVector [[buffer(1)]],
    constant uint32_t& dim [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    threadgroup float* sharedWarpSums [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint tgIdx [[threadgroup_position_in_grid]]
) {
    uint dimVec4 = dim / 4;
    device const float4* inVec4 = (device const float4*)(inVector + ((uint64_t)tgIdx * dim));
    device const float* inVec = inVector + ((uint64_t)tgIdx * dim);
    float localSum = 0.0f;
    for (uint i = tid; i < dimVec4; i += tgSize) {
        float4 v = inVec4[i];
        localSum += dot(v, v);
    }
    for (uint i = dimVec4 * 4 + tid; i < dim; i += tgSize) {
        float v = inVec[i];
        localSum += v * v;
    }
    float totalSum = threadgroup_reduce_sum(localSum, sharedWarpSums, tid, tgSize);
    float invRms = rsqrt(totalSum / (float)dim + eps);
    device float4* outVec4 = (device float4*)(outVector + ((uint64_t)tgIdx * dim));
    device float* outVec = outVector + ((uint64_t)tgIdx * dim);
    for (uint i = tid; i < dimVec4; i += tgSize) {
        outVec4[i] = inVec4[i] * invRms;
    }
    for (uint i = dimVec4 * 4 + tid; i < dim; i += tgSize) {
        outVec[i] = inVec[i] * invRms;
    }
}

/// Elementwise out = in * bf16Vector * scalar (Gemma 4 router input transform:
/// rmsnorm(x) * router.scale * hidden_size^-0.5).
kernel void mul_by_bf16_vector(
    device const float* inVector [[buffer(0)]],
    device const uchar* vecBuffer [[buffer(1)]],
    device float* outVector [[buffer(2)]],
    constant uint64_t& vecOffset [[buffer(3)]],
    constant uint32_t& dim [[buffer(4)]],
    constant float& scalar [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= dim) return;
    float s = read_bf16_unaligned(vecBuffer + vecOffset + ((uint64_t)i * 2));
    outVector[i] = inVector[i] * s * scalar;
}

/// In-place multiply of a float vector by a scalar (embedding scale, layer_scalar).
kernel void scale_vector_inplace(
    device float* vecBuffer [[buffer(0)]],
    constant uint32_t& dim [[buffer(1)]],
    constant float& scalar [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= dim) return;
    vecBuffer[i] *= scalar;
}

/// Applies Gemma 4's per-expert routing scale to the selected top-k weights.
kernel void apply_topk_per_expert_scale(
    device float* routingWeights [[buffer(0)]],
    device const uint32_t* expertIndices [[buffer(1)]],
    device const uchar* scaleBuffer [[buffer(2)]],
    constant uint64_t& scaleOffset [[buffer(3)]],
    constant uint32_t& topK [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= topK) return;
    float s = read_bf16_unaligned(scaleBuffer + scaleOffset + ((uint64_t)expertIndices[i] * 2));
    routingWeights[i] *= s;
}

/// Stores K/V into the layer's KV cache with an explicit cache stride. Gemma 4
/// mixes head counts and head dims across layer types (8x256 sliding, 2x512
/// global) while the cache is allocated with a single uniform stride.
kernel void store_kv_cache_gemma_f16(
    device const float* kVector [[buffer(0)]],
    device const float* vVector [[buffer(1)]],
    device half* kCacheBuffer [[buffer(2)]],
    device half* vCacheBuffer [[buffer(3)]],
    constant uint32_t& tokenPos [[buffer(4)]],
    constant uint32_t& numKvHeads [[buffer(5)]],
    constant uint32_t& headDim [[buffer(6)]],
    constant uint32_t& cacheStride [[buffer(7)]],
    constant uint32_t& ringLen [[buffer(8)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint elemIdx = pos.x;
    uint tokenIdx = pos.y;
    uint32_t kvStride = numKvHeads * headDim;
    if (elemIdx >= kvStride) return;
    uint32_t effectivePos = tokenPos + tokenIdx;
    // Sliding-window ring layout (Gemma 4): the slot region holds only ringLen
    // positions; physical row = logical position % ringLen. ringLen == 0 = linear.
    if (ringLen > 0) { effectivePos = effectivePos % ringLen; }
    uint32_t inOffset = (tokenIdx * kvStride) + elemIdx;
    uint32_t cacheOffset = (effectivePos * cacheStride) + elemIdx;
    kCacheBuffer[cacheOffset] = half(kVector[inOffset]);
    vCacheBuffer[cacheOffset] = half(vVector[inOffset]);
}

kernel void store_kv_cache_gemma(
    device const float* kVector [[buffer(0)]],
    device const float* vVector [[buffer(1)]],
    device float* kCacheBuffer [[buffer(2)]],
    device float* vCacheBuffer [[buffer(3)]],
    constant uint32_t& tokenPos [[buffer(4)]],
    constant uint32_t& numKvHeads [[buffer(5)]],
    constant uint32_t& headDim [[buffer(6)]],
    constant uint32_t& cacheStride [[buffer(7)]],
    constant uint32_t& ringLen [[buffer(8)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint elemIdx = pos.x;
    uint tokenIdx = pos.y;
    uint32_t kvStride = numKvHeads * headDim;
    if (elemIdx >= kvStride) return;
    uint32_t effectivePos = tokenPos + tokenIdx;
    // Sliding-window ring layout (Gemma 4): physical row = position % ringLen.
    if (ringLen > 0) { effectivePos = effectivePos % ringLen; }
    uint32_t inOffset = (tokenIdx * kvStride) + elemIdx;
    uint32_t cacheOffset = (effectivePos * cacheStride) + elemIdx;
    kCacheBuffer[cacheOffset] = kVector[inOffset];
    vCacheBuffer[cacheOffset] = vVector[inOffset];
}

/// Gemma 4 grouped-query attention decode. One threadgroup (32 lanes) per query
/// head. Unlike the standard kernel this takes an explicit `scaling` (Gemma 4
/// uses 1.0), a sliding `windowSize`, and an explicit cache stride.
kernel void gqa_attention_decode_gemma_f16(
    device const float* qVector [[buffer(0)]],
    device const half* kCacheBuffer [[buffer(1)]],
    device const half* vCacheBuffer [[buffer(2)]],
    device float* attnOutBuffer [[buffer(3)]],
    constant uint32_t& seqLen [[buffer(4)]],
    constant uint32_t& numQHeads [[buffer(5)]],
    constant uint32_t& numKvHeads [[buffer(6)]],
    constant uint32_t& headDim [[buffer(7)]],
    constant uint32_t& windowSize [[buffer(8)]],
    constant float& scaling [[buffer(9)]],
    constant uint32_t& cacheStride [[buffer(10)]],
    constant uint32_t& ringLen [[buffer(11)]],
    uint tgIdx [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint qHeadIdx = tgIdx;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;
    uint32_t qHeadBase = qHeadIdx * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    uint32_t currentSeqLen = (seqLen == 0) ? 1 : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + 1) : seqLen);
    uint32_t winStart = (windowSize > 0 && currentSeqLen > windowSize) ? (currentSeqLen - windowSize) : 0;

    uint32_t headDimVec = headDim / 4;
    device const float4* qVec = (device const float4*)(qVector + qHeadBase);

    float4 acc[32];
    for (uint32_t i = 0; i < 32; i++) acc[i] = float4(0.0f);
    float m = -1e20f;
    float l = 0.0f;

    // Sliding-window ring layout (Gemma 4): physical row = position % ringLen;
    // ringLen == 0 = linear cache. The read window spans < ringLen consecutive
    // positions, so a running slot with a wrap check replaces per-position modulo.
    uint32_t tauSlot = (ringLen > 0) ? (winStart % ringLen) : winStart;
    for (uint32_t tau = winStart; tau < currentSeqLen; tau++, tauSlot++) {
        if (ringLen > 0 && tauSlot >= ringLen) { tauSlot = 0; }
        device const half* kVec = kCacheBuffer + (uint64_t)tauSlot * cacheStride + kvHeadBase;
        float partial = 0.0f;
        for (uint32_t i = laneId; i < headDimVec; i += 32) {
            uint32_t e = i * 4;
            float4 kk = float4(float(kVec[e + 0]), float(kVec[e + 1]), float(kVec[e + 2]), float(kVec[e + 3]));
            partial += dot(qVec[i], kk);
        }
        float score = simd_sum(partial) * scaling;
        float m_prev = m;
        m = max(m, score);
        float alpha = exp(m_prev - m);
        float beta = exp(score - m);
        l = l * alpha + beta;

        device const half* vVec = vCacheBuffer + (uint64_t)tauSlot * cacheStride + kvHeadBase;
        for (uint32_t i = laneId, slot = 0; i < headDimVec; i += 32, slot++) {
            uint32_t e = i * 4;
            float4 vv = float4(float(vVec[e + 0]), float(vVec[e + 1]), float(vVec[e + 2]), float(vVec[e + 3]));
            acc[slot] = acc[slot] * alpha + vv * beta;
        }
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device float4* outVec = (device float4*)(attnOutBuffer + qHeadBase);
    for (uint32_t i = laneId, slot = 0; i < headDimVec; i += 32, slot++) {
        outVec[i] = acc[slot] * invL;
    }
}

kernel void gqa_attention_decode_gemma(
    device const float* qVector [[buffer(0)]],
    device const float* kCacheBuffer [[buffer(1)]],
    device const float* vCacheBuffer [[buffer(2)]],
    device float* attnOutBuffer [[buffer(3)]],
    constant uint32_t& seqLen [[buffer(4)]],
    constant uint32_t& numQHeads [[buffer(5)]],
    constant uint32_t& numKvHeads [[buffer(6)]],
    constant uint32_t& headDim [[buffer(7)]],
    constant uint32_t& windowSize [[buffer(8)]],
    constant float& scaling [[buffer(9)]],
    constant uint32_t& cacheStride [[buffer(10)]],
    constant uint32_t& ringLen [[buffer(11)]],
    uint tgIdx [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint qHeadIdx = tgIdx;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;
    uint32_t qHeadBase = qHeadIdx * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    uint32_t currentSeqLen = (seqLen == 0) ? 1 : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + 1) : seqLen);
    uint32_t winStart = (windowSize > 0 && currentSeqLen > windowSize) ? (currentSeqLen - windowSize) : 0;

    uint32_t headDimVec = headDim / 4;
    device const float4* qVec = (device const float4*)(qVector + qHeadBase);

    float4 acc[32];
    for (uint32_t i = 0; i < 32; i++) acc[i] = float4(0.0f);
    float m = -1e20f;
    float l = 0.0f;

    // Sliding-window ring layout (Gemma 4): physical row = position % ringLen.
    uint32_t tauSlot = (ringLen > 0) ? (winStart % ringLen) : winStart;
    for (uint32_t tau = winStart; tau < currentSeqLen; tau++, tauSlot++) {
        if (ringLen > 0 && tauSlot >= ringLen) { tauSlot = 0; }
        device const float4* kVec = (device const float4*)(kCacheBuffer + (uint64_t)tauSlot * cacheStride + kvHeadBase);
        float partial = 0.0f;
        for (uint32_t i = laneId; i < headDimVec; i += 32) {
            partial += dot(qVec[i], kVec[i]);
        }
        float score = simd_sum(partial) * scaling;
        float m_prev = m;
        m = max(m, score);
        float alpha = exp(m_prev - m);
        float beta = exp(score - m);
        l = l * alpha + beta;

        device const float4* vVec = (device const float4*)(vCacheBuffer + (uint64_t)tauSlot * cacheStride + kvHeadBase);
        for (uint32_t i = laneId, slot = 0; i < headDimVec; i += 32, slot++) {
            acc[slot] = acc[slot] * alpha + vVec[i] * beta;
        }
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device float4* outVec = (device float4*)(attnOutBuffer + qHeadBase);
    for (uint32_t i = laneId, slot = 0; i < headDimVec; i += 32, slot++) {
        outVec[i] = acc[slot] * invL;
    }
}

/// Stores K/V into the layer's FP8 KV cache with an explicit cache stride and per-head
/// INT8 scales (Gemma 4). Mirrors store_kv_cache_gemma_f16 but quantizes to int8 and
/// writes a per-(token, kv-head) dequant scale, matching store_kv_cache_fp8's scheme.
kernel void store_kv_cache_gemma_fp8(
    device const float* kVector [[buffer(0)]],
    device const float* vVector [[buffer(1)]],
    device char* kCacheBuffer [[buffer(2)]],
    device char* vCacheBuffer [[buffer(3)]],
    device half* kScaleBuffer [[buffer(4)]],
    device half* vScaleBuffer [[buffer(5)]],
    constant uint32_t& tokenPos [[buffer(6)]],
    constant uint32_t& numKvHeads [[buffer(7)]],
    constant uint32_t& headDim [[buffer(8)]],
    constant uint32_t& cacheStride [[buffer(9)]],
    constant uint32_t& ringLen [[buffer(10)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]
) {
    uint kvHeadIdx = tgPos.x;
    uint tokenIdx = tgPos.y;
    uint laneId = tid.x;
    if (kvHeadIdx >= numKvHeads) return;

    uint32_t effectivePos = tokenPos + tokenIdx;
    // Sliding-window ring layout (Gemma 4): physical row = position % ringLen;
    // the per-(token, head) scale lives at the same ring row.
    if (ringLen > 0) { effectivePos = effectivePos % ringLen; }
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t inBase = tokenIdx * kvStride + kvHeadIdx * headDim;
    uint32_t cacheHeadBase = effectivePos * cacheStride + kvHeadIdx * headDim;
    uint32_t scaleIdx = effectivePos * numKvHeads + kvHeadIdx;

    float local_max_k = 0.0f;
    float local_max_v = 0.0f;
    for (uint32_t d = laneId; d < headDim; d += 32) {
        local_max_k = max(local_max_k, abs(kVector[inBase + d]));
        local_max_v = max(local_max_v, abs(vVector[inBase + d]));
    }
    float scale_k = max(simd_max(local_max_k), 1e-7f) / 127.0f;
    float scale_v = max(simd_max(local_max_v), 1e-7f) / 127.0f;
    float inv_scale_k = 1.0f / scale_k;
    float inv_scale_v = 1.0f / scale_v;

    if (laneId == 0) {
        kScaleBuffer[scaleIdx] = half(scale_k);
        vScaleBuffer[scaleIdx] = half(scale_v);
    }

    for (uint32_t d = laneId; d < headDim; d += 32) {
        float qk = clamp(round(kVector[inBase + d] * inv_scale_k), -127.0f, 127.0f);
        float qv = clamp(round(vVector[inBase + d] * inv_scale_v), -127.0f, 127.0f);
        kCacheBuffer[cacheHeadBase + d] = char(qk);
        vCacheBuffer[cacheHeadBase + d] = char(qv);
    }
}

/// Gemma 4 grouped-query attention decode over an INT8 KV cache with per-head dequant
/// scales. Same explicit scaling/window/cacheStride contract as gqa_attention_decode_gemma.
kernel void gqa_attention_decode_gemma_fp8(
    device const float* qVector [[buffer(0)]],
    device const char* kCacheBuffer [[buffer(1)]],
    device const char* vCacheBuffer [[buffer(2)]],
    device const half* kScaleBuffer [[buffer(3)]],
    device const half* vScaleBuffer [[buffer(4)]],
    device float* attnOutBuffer [[buffer(5)]],
    constant uint32_t& seqLen [[buffer(6)]],
    constant uint32_t& numQHeads [[buffer(7)]],
    constant uint32_t& numKvHeads [[buffer(8)]],
    constant uint32_t& headDim [[buffer(9)]],
    constant uint32_t& windowSize [[buffer(10)]],
    constant float& scaling [[buffer(11)]],
    constant uint32_t& cacheStride [[buffer(12)]],
    constant uint32_t& ringLen [[buffer(13)]],
    uint tgIdx [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint qHeadIdx = tgIdx;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;
    uint32_t qHeadBase = qHeadIdx * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    uint32_t currentSeqLen = (seqLen == 0) ? 1 : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + 1) : seqLen);
    uint32_t winStart = (windowSize > 0 && currentSeqLen > windowSize) ? (currentSeqLen - windowSize) : 0;

    uint32_t headDimVec = headDim / 4;
    device const float4* qVec = (device const float4*)(qVector + qHeadBase);

    float4 acc[32];
    for (uint32_t i = 0; i < 32; i++) acc[i] = float4(0.0f);
    float m = -1e20f;
    float l = 0.0f;

    // Sliding-window ring layout (Gemma 4): K/V rows AND per-(token, head)
    // scales live at position % ringLen.
    uint32_t tauSlot = (ringLen > 0) ? (winStart % ringLen) : winStart;
    for (uint32_t tau = winStart; tau < currentSeqLen; tau++, tauSlot++) {
        if (ringLen > 0 && tauSlot >= ringLen) { tauSlot = 0; }
        float kScale = float(kScaleBuffer[tauSlot * numKvHeads + kvHeadIdx]);
        device const char* kBase = kCacheBuffer + (uint64_t)tauSlot * cacheStride + kvHeadBase;
        float partial = 0.0f;
        for (uint32_t i = laneId; i < headDimVec; i += 32) {
            uint32_t e = i * 4;
            float4 kk = float4(float(kBase[e + 0]), float(kBase[e + 1]), float(kBase[e + 2]), float(kBase[e + 3]));
            partial += dot(qVec[i], kk);
        }
        float score = simd_sum(partial) * kScale * scaling;
        float m_prev = m;
        m = max(m, score);
        float alpha = exp(m_prev - m);
        float beta = exp(score - m);
        l = l * alpha + beta;

        float vScale = float(vScaleBuffer[tauSlot * numKvHeads + kvHeadIdx]);
        device const char* vBase = vCacheBuffer + (uint64_t)tauSlot * cacheStride + kvHeadBase;
        float beta_vScale = beta * vScale;
        for (uint32_t i = laneId, slot = 0; i < headDimVec; i += 32, slot++) {
            uint32_t e = i * 4;
            float4 vv = float4(float(vBase[e + 0]), float(vBase[e + 1]), float(vBase[e + 2]), float(vBase[e + 3]));
            acc[slot] = acc[slot] * alpha + vv * beta_vScale;
        }
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device float4* outVec = (device float4*)(attnOutBuffer + qHeadBase);
    for (uint32_t i = laneId, slot = 0; i < headDimVec; i += 32, slot++) {
        outVec[i] = acc[slot] * invL;
    }
}

// ============================================================================
// Gemma 4 JetSpec tree verification kernels
// ============================================================================
// Gemma 4's hybrid sliding/global attention needs per-layer head dims (256 / 512),
// a sliding window, explicit cache stride, and attention scaling 1.0. Tree node
// positions are non-contiguous (basePos + depth), so these mirror the decode/store
// Gemma kernels but read a depths buffer and a tree-causal mask.

/// Gemma 4 tree-causal GQA verification (FP32 KV cache). One threadgroup (32 lanes)
/// per (node, query head). Attends to the sliding-window prefix plus masked ancestors.
kernel void gqa_attention_tree_verify_gemma(
    device const float* qVector [[buffer(0)]],          // [numNodes, numQHeads, headDim]
    device const float* kCacheBuffer [[buffer(1)]],     // [(prefixLen + maxDepth), cacheStride]
    device const float* vCacheBuffer [[buffer(2)]],
    device const float* treeMaskBuffer [[buffer(3)]],   // [numNodes, numNodes]
    device const uint32_t* depthsBuffer [[buffer(4)]],  // [numNodes]
    device float* attnOutBuffer [[buffer(5)]],          // [numNodes, numQHeads, headDim]
    constant uint32_t& prefixLen [[buffer(6)]],
    constant uint32_t& numNodes [[buffer(7)]],
    constant uint32_t& numQHeads [[buffer(8)]],
    constant uint32_t& numKvHeads [[buffer(9)]],
    constant uint32_t& headDim [[buffer(10)]],
    constant uint32_t& windowSize [[buffer(11)]],
    constant float& scaling [[buffer(12)]],
    constant uint32_t& cacheStride [[buffer(13)]],
    constant uint32_t& ringLen [[buffer(14)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint qHeadIdx = tgPos.x;
    uint nodeIdx = tgPos.y;
    if (qHeadIdx >= numQHeads || nodeIdx >= numNodes) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;
    uint32_t qHeadBase = nodeIdx * numQHeads * headDim + qHeadIdx * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    uint32_t nodePos = prefixLen + depthsBuffer[nodeIdx];
    uint32_t curLen = nodePos + 1;
    uint32_t winStart = (windowSize > 0 && curLen > windowSize) ? (curLen - windowSize) : 0;

    uint32_t headDimVec = headDim / 4;
    device const float4* qVec = (device const float4*)(qVector + qHeadBase);

    float4 acc[32];
    for (uint32_t i = 0; i < 32; i++) acc[i] = float4(0.0f);
    float m = -1e20f;
    float l = 0.0f;

    // Sliding-window ring layout (Gemma 4): prefix rows live at position % ringLen.
    uint32_t tauSlot = (ringLen > 0) ? (winStart % ringLen) : winStart;
    for (uint32_t tau = winStart; tau < prefixLen; tau++, tauSlot++) {
        if (ringLen > 0 && tauSlot >= ringLen) { tauSlot = 0; }
        device const float4* kVec = (device const float4*)(kCacheBuffer + (uint64_t)tauSlot * cacheStride + kvHeadBase);
        float partial = 0.0f;
        for (uint32_t i = laneId; i < headDimVec; i += 32) partial += dot(qVec[i], kVec[i]);
        float score = simd_sum(partial) * scaling;
        float m_prev = m;
        m = max(m, score);
        float alpha = exp(m_prev - m);
        float beta = exp(score - m);
        l = l * alpha + beta;
        device const float4* vVec = (device const float4*)(vCacheBuffer + (uint64_t)tauSlot * cacheStride + kvHeadBase);
        for (uint32_t i = laneId, slot = 0; i < headDimVec; i += 32, slot++) {
            acc[slot] = acc[slot] * alpha + vVec[i] * beta;
        }
    }

    for (uint32_t k = 0; k < numNodes; k++) {
        float maskVal = treeMaskBuffer[nodeIdx * numNodes + k];
        if (maskVal < -1e4f) continue;
        uint32_t treePos = prefixLen + depthsBuffer[k];
        if (treePos < winStart) continue;
        // Tree node k occupies ring slot (prefixLen + k) % ringLen; only its RoPE
        // position uses prefixLen + depth[k].
        uint32_t slotIdx = prefixLen + k;
        if (ringLen > 0) { slotIdx = slotIdx % ringLen; }
        device const float4* kVec = (device const float4*)(kCacheBuffer + (uint64_t)slotIdx * cacheStride + kvHeadBase);
        float partial = 0.0f;
        for (uint32_t i = laneId; i < headDimVec; i += 32) partial += dot(qVec[i], kVec[i]);
        float score = (simd_sum(partial) * scaling) + maskVal;
        float m_prev = m;
        m = max(m, score);
        float alpha = exp(m_prev - m);
        float beta = exp(score - m);
        l = l * alpha + beta;
        device const float4* vVec = (device const float4*)(vCacheBuffer + (uint64_t)slotIdx * cacheStride + kvHeadBase);
        for (uint32_t i = laneId, slot = 0; i < headDimVec; i += 32, slot++) {
            acc[slot] = acc[slot] * alpha + vVec[i] * beta;
        }
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device float4* outVec = (device float4*)(attnOutBuffer + qHeadBase);
    for (uint32_t i = laneId, slot = 0; i < headDimVec; i += 32, slot++) {
        outVec[i] = acc[slot] * invL;
    }
}

/// Gemma 4 tree-causal GQA verification (FP16 KV cache).
kernel void gqa_attention_tree_verify_gemma_f16(
    device const float* qVector [[buffer(0)]],
    device const half* kCacheBuffer [[buffer(1)]],
    device const half* vCacheBuffer [[buffer(2)]],
    device const float* treeMaskBuffer [[buffer(3)]],
    device const uint32_t* depthsBuffer [[buffer(4)]],
    device float* attnOutBuffer [[buffer(5)]],
    constant uint32_t& prefixLen [[buffer(6)]],
    constant uint32_t& numNodes [[buffer(7)]],
    constant uint32_t& numQHeads [[buffer(8)]],
    constant uint32_t& numKvHeads [[buffer(9)]],
    constant uint32_t& headDim [[buffer(10)]],
    constant uint32_t& windowSize [[buffer(11)]],
    constant float& scaling [[buffer(12)]],
    constant uint32_t& cacheStride [[buffer(13)]],
    constant uint32_t& ringLen [[buffer(14)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint qHeadIdx = tgPos.x;
    uint nodeIdx = tgPos.y;
    if (qHeadIdx >= numQHeads || nodeIdx >= numNodes) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;
    uint32_t qHeadBase = nodeIdx * numQHeads * headDim + qHeadIdx * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;

    uint32_t nodePos = prefixLen + depthsBuffer[nodeIdx];
    uint32_t curLen = nodePos + 1;
    uint32_t winStart = (windowSize > 0 && curLen > windowSize) ? (curLen - windowSize) : 0;

    uint32_t headDimVec = headDim / 4;
    device const float4* qVec = (device const float4*)(qVector + qHeadBase);

    float4 acc[32];
    for (uint32_t i = 0; i < 32; i++) acc[i] = float4(0.0f);
    float m = -1e20f;
    float l = 0.0f;

    // Sliding-window ring layout (Gemma 4): prefix rows live at position % ringLen.
    uint32_t tauSlot = (ringLen > 0) ? (winStart % ringLen) : winStart;
    for (uint32_t tau = winStart; tau < prefixLen; tau++, tauSlot++) {
        if (ringLen > 0 && tauSlot >= ringLen) { tauSlot = 0; }
        device const half* kBase = kCacheBuffer + (uint64_t)tauSlot * cacheStride + kvHeadBase;
        float partial = 0.0f;
        for (uint32_t i = laneId; i < headDimVec; i += 32) {
            uint32_t e = i * 4;
            float4 kk = float4(float(kBase[e + 0]), float(kBase[e + 1]), float(kBase[e + 2]), float(kBase[e + 3]));
            partial += dot(qVec[i], kk);
        }
        float score = simd_sum(partial) * scaling;
        float m_prev = m;
        m = max(m, score);
        float alpha = exp(m_prev - m);
        float beta = exp(score - m);
        l = l * alpha + beta;
        device const half* vBase = vCacheBuffer + (uint64_t)tauSlot * cacheStride + kvHeadBase;
        for (uint32_t i = laneId, slot = 0; i < headDimVec; i += 32, slot++) {
            uint32_t e = i * 4;
            float4 vv = float4(float(vBase[e + 0]), float(vBase[e + 1]), float(vBase[e + 2]), float(vBase[e + 3]));
            acc[slot] = acc[slot] * alpha + vv * beta;
        }
    }

    for (uint32_t k = 0; k < numNodes; k++) {
        float maskVal = treeMaskBuffer[nodeIdx * numNodes + k];
        if (maskVal < -1e4f) continue;
        uint32_t treePos = prefixLen + depthsBuffer[k];
        if (treePos < winStart) continue;
        // Tree node k occupies ring slot (prefixLen + k) % ringLen; only its RoPE
        // position uses prefixLen + depth[k].
        uint32_t slotIdx = prefixLen + k;
        if (ringLen > 0) { slotIdx = slotIdx % ringLen; }
        device const half* kBase = kCacheBuffer + (uint64_t)slotIdx * cacheStride + kvHeadBase;
        float partial = 0.0f;
        for (uint32_t i = laneId; i < headDimVec; i += 32) {
            uint32_t e = i * 4;
            float4 kk = float4(float(kBase[e + 0]), float(kBase[e + 1]), float(kBase[e + 2]), float(kBase[e + 3]));
            partial += dot(qVec[i], kk);
        }
        float score = (simd_sum(partial) * scaling) + maskVal;
        float m_prev = m;
        m = max(m, score);
        float alpha = exp(m_prev - m);
        float beta = exp(score - m);
        l = l * alpha + beta;
        device const half* vBase = vCacheBuffer + (uint64_t)slotIdx * cacheStride + kvHeadBase;
        for (uint32_t i = laneId, slot = 0; i < headDimVec; i += 32, slot++) {
            uint32_t e = i * 4;
            float4 vv = float4(float(vBase[e + 0]), float(vBase[e + 1]), float(vBase[e + 2]), float(vBase[e + 3]));
            acc[slot] = acc[slot] * alpha + vv * beta;
        }
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device float4* outVec = (device float4*)(attnOutBuffer + qHeadBase);
    for (uint32_t i = laneId, slot = 0; i < headDimVec; i += 32, slot++) {
        outVec[i] = acc[slot] * invL;
    }
}

/// Tree-aware proportional RoPE (Gemma 4 global layers). Pairs element `i` with
/// `i + headDim/2` and uses the full `headDim` as the frequency denominator, rotating
/// only the first `rotaryDim/2` angle pairs; position = tokenPos + nodeDepth.
kernel void apply_rope_tree_proportional(
    device float* qkVector [[buffer(0)]],
    device const uint32_t* nodeDepths [[buffer(1)]],
    constant uint32_t& tokenPos [[buffer(2)]],
    constant uint32_t& numHeads [[buffer(3)]],
    constant uint32_t& headDim [[buffer(4)]],
    constant uint32_t& rotaryDim [[buffer(5)]],
    constant uint32_t& headStride [[buffer(6)]],
    constant float& ropeTheta [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint headIdx = pos.x;
    uint nodeIdx = pos.y;
    if (headIdx >= numHeads) return;

    uint32_t effectivePos = tokenPos + nodeDepths[nodeIdx];
    uint64_t headBase = (uint64_t)nodeIdx * ((uint64_t)numHeads * headStride) + ((uint64_t)headIdx * headStride);
    uint32_t halfHead = headDim / 2;
    uint32_t active = rotaryDim / 2;

    for (uint32_t i = 0; i < active; i++) {
        float exponent = (2.0f * (float)i) / (float)headDim;
        float freq = 1.0f / pow(ropeTheta, exponent);
        float angle = (float)effectivePos * freq;
        float cosVal = cos(angle);
        float sinVal = sin(angle);

        uint64_t idx0 = headBase + i;
        uint64_t idx1 = headBase + i + halfHead;

        float v0 = qkVector[idx0];
        float v1 = qkVector[idx1];

        qkVector[idx0] = v0 * cosVal - v1 * sinVal;
        qkVector[idx1] = v0 * sinVal + v1 * cosVal;
    }
}

// ============================================================================
// MARK: - DeepSeek V4.1 numerics
//
// Four weight formats the rest of the engine does not carry:
//   * dense linears: E4M3 with ue8m0 scales on a 32x32 block grid
//     (the existing `fp8_block_gemv` covers the 128x128 DeepSeek-V3 grid),
//   * routed experts: MXFP4 (E2M1, two values per byte) with one E8M0 scale
//     per 32 values,
//   * Engram table rows: E4M3 with one E8M0 scale per 32, dequantized when the
//     row arrives from disk,
//   * mHC: a Sinkhorn-normalized mixing matrix over the hyper-connection
//     streams.
//
// These are deliberately self-contained: they share only the fp8/bf16 helpers
// above, so a change here cannot perturb any other family's kernels.
// ============================================================================

/// Unpacks one MXFP4 (E2M1) nibble. Values are the standard OCP table:
/// exp 00 -> {0, 0.5}, 01 -> {1, 1.5}, 10 -> {2, 3}, 11 -> {4, 6}.
inline float dsv41_unpack_e2m1(uchar nibble) {
    const float table[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    float magnitude = table[nibble & 0x07];
    return (nibble & 0x08) ? -magnitude : magnitude;
}

/// MSL Kernel: 32x32 block-scaled FP8 GEMV (y = W_e4m3 * x, ue8m0 scales).
/// Weight layout: [outDim][inDim] E4M3, scales [outDim/32][inDim/32] E8M0.
/// Grid: (outDim, batchSize, 1); one thread per output row.
kernel void dsv41_fp8_block32_gemv(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const float* inputVector [[buffer(2)]],
    device float* outputVector [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    constant uint32_t& inputRowStride [[buffer(8)]],
    constant uint32_t& outputRowStride [[buffer(9)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint row = pos.x;
    uint tokenIdx = pos.y;
    if (row >= outDim || (inDim % 32u) != 0u) return;

    const uint32_t blockCount = inDim / 32u;
    const uint32_t scaleRowBase = (row / 32u) * blockCount;
    uint32_t inStride = inputRowStride != 0u ? inputRowStride : inDim;
    uint32_t outStride = outputRowStride != 0u ? outputRowStride : outDim;
    device const uchar* wPtr = rawWeightBuffer + weightOffset + ((uint64_t)row * inDim);
    device const float* xPtr = inputVector + ((uint64_t)tokenIdx * inStride);

    float total = 0.0f;
    for (uint32_t block = 0; block < blockCount; ++block) {
        float blockScale = decode_e8m0_scale(rawScaleBuffer[scaleOffset + scaleRowBase + block]);
        uint32_t base = block * 32u;
        float blockDot = 0.0f;
        for (uint32_t i = 0; i < 8; ++i) {
            uint32_t at = base + i * 4u;
            uchar4 w4 = *(device const uchar4*)(wPtr + at);
            float4 x4 = *(device const float4*)(xPtr + at);
            blockDot += unpack_e4m3(w4.x) * x4.x;
            blockDot += unpack_e4m3(w4.y) * x4.y;
            blockDot += unpack_e4m3(w4.z) * x4.z;
            blockDot += unpack_e4m3(w4.w) * x4.w;
        }
        total += blockDot * blockScale;
    }
    outputVector[((uint64_t)tokenIdx * outStride) + row] = total;
}

/// MSL Kernel: 32x32 block-scaled FP8 GEMV, one threadgroup per (row, position).
///
/// `dsv41_fp8_block32_gemv` gives a thread a whole row, so each thread walks 40-256
/// blocks of a 1,280-8,192-wide reduction with a byte load per value. The grid is
/// wide, but every lane's loads sit a full row apart from its neighbour's, so a warp
/// touches 32 sectors per 32 bytes requested. That is the whole dense half of this
/// model at decode (~6.2 GB of E4M3 per token) and it settled at ~90 GB/s where the
/// attention kernels here measure ~390 GB/s of gathered reads
/// (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #20").
///
/// Here a threadgroup owns one output row: lane `l` covers blocks `l, l + lanes, ...`,
/// so a warp's 32 lanes read 32 adjacent 32-byte blocks — one contiguous 1 KB window
/// per step — and the reduction is a `simd_sum` per lane group plus one lane-0 pass
/// over the partials. The scale grid is the checkpoint's 32x32 one, so 32 consecutive
/// rows share a scale row and a lane reads its byte per block exactly as the
/// one-thread form does.
///
/// Grid: (outDim * batchSize, 1, 1) flat, `row = groupIdx % outDim` and the token is
/// `groupIdx / outDim`, the shape `bf16_gemv_rows` already uses. `[[threadgroup(0)]]`
/// needs one float per 32 lanes.
kernel void dsv41_fp8_block32_gemv_rows(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const float* inputVector [[buffer(2)]],
    device float* outputVector [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    constant uint32_t& inputRowStride [[buffer(8)]],
    constant uint32_t& outputRowStride [[buffer(9)]],
    threadgroup float* partials [[threadgroup(0)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (inDim == 0u || outDim == 0u || (inDim % 32u) != 0u) return;

    uint32_t row = groupIdx % outDim;
    uint32_t tokenIdx = groupIdx / outDim;
    uint32_t inStride = inputRowStride != 0u ? inputRowStride : inDim;
    uint32_t outStride = outputRowStride != 0u ? outputRowStride : outDim;
    uint32_t blockCount = inDim / 32u;
    uint32_t scaleRowBase = (row / 32u) * blockCount;
    device const uchar* wRow = rawWeightBuffer + weightOffset + ((uint64_t)row * inDim);
    device const uchar* sRow = rawScaleBuffer + scaleOffset + scaleRowBase;
    device const float* xRow = inputVector + ((uint64_t)tokenIdx * inStride);

    // Two accumulators rather than one: the block loop is short (40-256 steps, one
    // per lane at 64 lanes), and a dependent FMA chain in a single register is the
    // same defect the attention kernel paid for (`Benchmarks/PERF_FINDINGS.md`,
    // "DSV4.1 #17").
    float dot0 = 0.0f;
    float dot1 = 0.0f;
    for (uint32_t block = lane; block < blockCount; block += laneCount) {
        float blockScale = decode_e8m0_scale(sRow[block]);
        uint32_t base = block * 32u;
        // 32 values per block: eight float4 of x against 32 contiguous weight bytes.
        uchar4 w0 = *(device const uchar4*)(wRow + base);
        uchar4 w1 = *(device const uchar4*)(wRow + base + 4u);
        uchar4 w2 = *(device const uchar4*)(wRow + base + 8u);
        uchar4 w3 = *(device const uchar4*)(wRow + base + 12u);
        uchar4 w4 = *(device const uchar4*)(wRow + base + 16u);
        uchar4 w5 = *(device const uchar4*)(wRow + base + 20u);
        uchar4 w6 = *(device const uchar4*)(wRow + base + 24u);
        uchar4 w7 = *(device const uchar4*)(wRow + base + 28u);
        device const float* x = xRow + base;
        float4 x0 = *(device const float4*)(x);
        float4 x1 = *(device const float4*)(x + 4u);
        float4 x2 = *(device const float4*)(x + 8u);
        float4 x3 = *(device const float4*)(x + 12u);
        float4 x4 = *(device const float4*)(x + 16u);
        float4 x5 = *(device const float4*)(x + 20u);
        float4 x6 = *(device const float4*)(x + 24u);
        float4 x7 = *(device const float4*)(x + 28u);
        float blockDot0 = 0.0f;
        blockDot0 += unpack_e4m3(w0.x) * x0.x;
        blockDot0 += unpack_e4m3(w0.y) * x0.y;
        blockDot0 += unpack_e4m3(w0.z) * x0.z;
        blockDot0 += unpack_e4m3(w0.w) * x0.w;
        blockDot0 += unpack_e4m3(w1.x) * x1.x;
        blockDot0 += unpack_e4m3(w1.y) * x1.y;
        blockDot0 += unpack_e4m3(w1.z) * x1.z;
        blockDot0 += unpack_e4m3(w1.w) * x1.w;
        blockDot0 += unpack_e4m3(w2.x) * x2.x;
        blockDot0 += unpack_e4m3(w2.y) * x2.y;
        blockDot0 += unpack_e4m3(w2.z) * x2.z;
        blockDot0 += unpack_e4m3(w2.w) * x2.w;
        blockDot0 += unpack_e4m3(w3.x) * x3.x;
        blockDot0 += unpack_e4m3(w3.y) * x3.y;
        blockDot0 += unpack_e4m3(w3.z) * x3.z;
        blockDot0 += unpack_e4m3(w3.w) * x3.w;
        float blockDot1 = 0.0f;
        blockDot1 += unpack_e4m3(w4.x) * x4.x;
        blockDot1 += unpack_e4m3(w4.y) * x4.y;
        blockDot1 += unpack_e4m3(w4.z) * x4.z;
        blockDot1 += unpack_e4m3(w4.w) * x4.w;
        blockDot1 += unpack_e4m3(w5.x) * x5.x;
        blockDot1 += unpack_e4m3(w5.y) * x5.y;
        blockDot1 += unpack_e4m3(w5.z) * x5.z;
        blockDot1 += unpack_e4m3(w5.w) * x5.w;
        blockDot1 += unpack_e4m3(w6.x) * x6.x;
        blockDot1 += unpack_e4m3(w6.y) * x6.y;
        blockDot1 += unpack_e4m3(w6.z) * x6.z;
        blockDot1 += unpack_e4m3(w6.w) * x6.w;
        blockDot1 += unpack_e4m3(w7.x) * x7.x;
        blockDot1 += unpack_e4m3(w7.y) * x7.y;
        blockDot1 += unpack_e4m3(w7.z) * x7.z;
        blockDot1 += unpack_e4m3(w7.w) * x7.w;
        dot0 += blockDot0 * blockScale;
        dot1 += blockDot1 * blockScale;
    }

    float warpTotal = simd_sum(dot0 + dot1);
    // A 32-lane threadgroup is one SIMD group, so the reduction is already complete
    // and the barrier below would be a full threadgroup sync for nothing. That shape
    // is what a tall, narrow row wants (`attn.wq_b` is 32,768 rows over 1,280
    // columns, i.e. 40 blocks, and 64 lanes left most of them idle).
    if (laneCount <= 32u) {
        if (lane == 0u) {
            outputVector[((uint64_t)tokenIdx * outStride) + row] = warpTotal;
        }
        return;
    }
    if (laneInSimd == 0u) partials[simdIdx] = warpTotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        float total = 0.0f;
        for (uint32_t group = 0; group < simdCount; ++group) {
            total += partials[group];
        }
        outputVector[((uint64_t)tokenIdx * outStride) + row] = total;
    }
}

/// MSL Kernel: `dsv41_fp8_block32_gemv_rows` over TWO output rows per threadgroup.
///
/// The coalesced form left `attn.wq_b` (32,768 rows over 1,280 columns) at 0.78x of
/// the one-thread form: 40 blocks per row at 64 lanes leaves 24 lanes idle, and the
/// grid asks for 32,768 threadgroups to fill a fifth of the machine at a time
/// (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #20"). The shared experts are the same
/// story from another angle: a 2,304-wide row is 72 blocks, so one row per group
/// spends most of a warp on one input vector that every row re-reads.
///
/// This form gives a threadgroup two consecutive output rows and one input token.
/// Each lane reads its input floats ONCE and its two rows' weight bytes and scales,
/// so the input traffic per row halves and the threadgroup count halves with it, the
/// trade `bf16_gemv_rows8x2` already won on `attn.wo_a`/`wo_b` (1.20x/1.34x) — and
/// four rows per threadgroup measured worse there because sixteen accumulators cost
/// more than the input they save.
///
/// MEASURED AND NOT WIRED. Unlike the BF16 case this form is a wash on every
/// published FP8 shape: 0.85-1.06x of the one-row form at one position and 0.98-1.10x
/// at a block of eight, with `attn.wq_b` the best it gets (1.04x, still slower than
/// the one-thread form) and the shared experts and `attn.wo_b` 5-15% slower
/// (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #21"). The extra row costs four more
/// accumulators and doubles the unpack work per lane while the input load it saves
/// was already served from cache, so what the two-row form was meant to halve was
/// never the cost. Nothing dispatches it; it stays as the baseline the form sweep
/// measures.
///
/// Grid: (((outDim + 1) / 2) * batchSize, 1, 1) flat, pair-major per token:
/// `pair = groupIdx % pairCount`, `token = groupIdx / pairCount`. The two rows are
/// consecutive, so they usually share the checkpoint's 32x32 scale row; at a
/// 32-row boundary they do not, which is why both bases are derived from their own
/// row. `[[threadgroup(0)]]` needs two floats per 32 lanes.
kernel void dsv41_fp8_block32_gemv_rows2(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const float* inputVector [[buffer(2)]],
    device float* outputVector [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    constant uint32_t& inputRowStride [[buffer(8)]],
    constant uint32_t& outputRowStride [[buffer(9)]],
    threadgroup float* partials [[threadgroup(0)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (inDim == 0u || outDim == 0u || (inDim % 32u) != 0u) return;

    uint32_t pairCount = (outDim + 1u) / 2u;
    uint32_t row0 = (groupIdx % pairCount) * 2u;
    uint32_t tokenIdx = groupIdx / pairCount;
    if (row0 >= outDim) return;
    uint32_t row1 = row0 + 1u;
    bool hasSecond = row1 < outDim;

    uint32_t inStride = inputRowStride != 0u ? inputRowStride : inDim;
    uint32_t outStride = outputRowStride != 0u ? outputRowStride : outDim;
    uint32_t blockCount = inDim / 32u;
    uint32_t scaleRow0 = (row0 / 32u) * blockCount;
    uint32_t scaleRow1 = hasSecond ? (row1 / 32u) * blockCount : scaleRow0;
    device const uchar* w0 = rawWeightBuffer + weightOffset + ((uint64_t)row0 * inDim);
    device const uchar* w1 = w0 + (hasSecond ? inDim : 0u);
    device const uchar* s0 = rawScaleBuffer + scaleOffset + scaleRow0;
    device const uchar* s1 = rawScaleBuffer + scaleOffset + scaleRow1;
    device const float* xRow = inputVector + ((uint64_t)tokenIdx * inStride);

    // Two accumulators per row, the same dependent-chain break the one-row form and
    // the attention kernel already needed (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1
    // #17").
    float dot0a = 0.0f;
    float dot0b = 0.0f;
    float dot1a = 0.0f;
    float dot1b = 0.0f;
    for (uint32_t block = lane; block < blockCount; block += laneCount) {
        uint32_t base = block * 32u;
        // One input block, shared by both rows: that is the whole point of the form.
        device const float* x = xRow + base;
        float4 x0 = *(device const float4*)(x);
        float4 x1 = *(device const float4*)(x + 4u);
        float4 x2 = *(device const float4*)(x + 8u);
        float4 x3 = *(device const float4*)(x + 12u);
        float4 x4 = *(device const float4*)(x + 16u);
        float4 x5 = *(device const float4*)(x + 20u);
        float4 x6 = *(device const float4*)(x + 24u);
        float4 x7 = *(device const float4*)(x + 28u);

        float scale0 = decode_e8m0_scale(s0[block]);
        uchar4 a0 = *(device const uchar4*)(w0 + base);
        uchar4 a1 = *(device const uchar4*)(w0 + base + 4u);
        uchar4 a2 = *(device const uchar4*)(w0 + base + 8u);
        uchar4 a3 = *(device const uchar4*)(w0 + base + 12u);
        uchar4 a4 = *(device const uchar4*)(w0 + base + 16u);
        uchar4 a5 = *(device const uchar4*)(w0 + base + 20u);
        uchar4 a6 = *(device const uchar4*)(w0 + base + 24u);
        uchar4 a7 = *(device const uchar4*)(w0 + base + 28u);
        float blockA0 = 0.0f;
        blockA0 += unpack_e4m3(a0.x) * x0.x;
        blockA0 += unpack_e4m3(a0.y) * x0.y;
        blockA0 += unpack_e4m3(a0.z) * x0.z;
        blockA0 += unpack_e4m3(a0.w) * x0.w;
        blockA0 += unpack_e4m3(a1.x) * x1.x;
        blockA0 += unpack_e4m3(a1.y) * x1.y;
        blockA0 += unpack_e4m3(a1.z) * x1.z;
        blockA0 += unpack_e4m3(a1.w) * x1.w;
        blockA0 += unpack_e4m3(a2.x) * x2.x;
        blockA0 += unpack_e4m3(a2.y) * x2.y;
        blockA0 += unpack_e4m3(a2.z) * x2.z;
        blockA0 += unpack_e4m3(a2.w) * x2.w;
        blockA0 += unpack_e4m3(a3.x) * x3.x;
        blockA0 += unpack_e4m3(a3.y) * x3.y;
        blockA0 += unpack_e4m3(a3.z) * x3.z;
        blockA0 += unpack_e4m3(a3.w) * x3.w;
        float blockA1 = 0.0f;
        blockA1 += unpack_e4m3(a4.x) * x4.x;
        blockA1 += unpack_e4m3(a4.y) * x4.y;
        blockA1 += unpack_e4m3(a4.z) * x4.z;
        blockA1 += unpack_e4m3(a4.w) * x4.w;
        blockA1 += unpack_e4m3(a5.x) * x5.x;
        blockA1 += unpack_e4m3(a5.y) * x5.y;
        blockA1 += unpack_e4m3(a5.z) * x5.z;
        blockA1 += unpack_e4m3(a5.w) * x5.w;
        blockA1 += unpack_e4m3(a6.x) * x6.x;
        blockA1 += unpack_e4m3(a6.y) * x6.y;
        blockA1 += unpack_e4m3(a6.z) * x6.z;
        blockA1 += unpack_e4m3(a6.w) * x6.w;
        blockA1 += unpack_e4m3(a7.x) * x7.x;
        blockA1 += unpack_e4m3(a7.y) * x7.y;
        blockA1 += unpack_e4m3(a7.z) * x7.z;
        blockA1 += unpack_e4m3(a7.w) * x7.w;
        dot0a += blockA0 * scale0;
        dot0b += blockA1 * scale0;

        if (!hasSecond) continue;
        float scale1 = decode_e8m0_scale(s1[block]);
        uchar4 b0 = *(device const uchar4*)(w1 + base);
        uchar4 b1 = *(device const uchar4*)(w1 + base + 4u);
        uchar4 b2 = *(device const uchar4*)(w1 + base + 8u);
        uchar4 b3 = *(device const uchar4*)(w1 + base + 12u);
        uchar4 b4 = *(device const uchar4*)(w1 + base + 16u);
        uchar4 b5 = *(device const uchar4*)(w1 + base + 20u);
        uchar4 b6 = *(device const uchar4*)(w1 + base + 24u);
        uchar4 b7 = *(device const uchar4*)(w1 + base + 28u);
        float blockB0 = 0.0f;
        blockB0 += unpack_e4m3(b0.x) * x0.x;
        blockB0 += unpack_e4m3(b0.y) * x0.y;
        blockB0 += unpack_e4m3(b0.z) * x0.z;
        blockB0 += unpack_e4m3(b0.w) * x0.w;
        blockB0 += unpack_e4m3(b1.x) * x1.x;
        blockB0 += unpack_e4m3(b1.y) * x1.y;
        blockB0 += unpack_e4m3(b1.z) * x1.z;
        blockB0 += unpack_e4m3(b1.w) * x1.w;
        blockB0 += unpack_e4m3(b2.x) * x2.x;
        blockB0 += unpack_e4m3(b2.y) * x2.y;
        blockB0 += unpack_e4m3(b2.z) * x2.z;
        blockB0 += unpack_e4m3(b2.w) * x2.w;
        blockB0 += unpack_e4m3(b3.x) * x3.x;
        blockB0 += unpack_e4m3(b3.y) * x3.y;
        blockB0 += unpack_e4m3(b3.z) * x3.z;
        blockB0 += unpack_e4m3(b3.w) * x3.w;
        float blockB1 = 0.0f;
        blockB1 += unpack_e4m3(b4.x) * x4.x;
        blockB1 += unpack_e4m3(b4.y) * x4.y;
        blockB1 += unpack_e4m3(b4.z) * x4.z;
        blockB1 += unpack_e4m3(b4.w) * x4.w;
        blockB1 += unpack_e4m3(b5.x) * x5.x;
        blockB1 += unpack_e4m3(b5.y) * x5.y;
        blockB1 += unpack_e4m3(b5.z) * x5.z;
        blockB1 += unpack_e4m3(b5.w) * x5.w;
        blockB1 += unpack_e4m3(b6.x) * x6.x;
        blockB1 += unpack_e4m3(b6.y) * x6.y;
        blockB1 += unpack_e4m3(b6.z) * x6.z;
        blockB1 += unpack_e4m3(b6.w) * x6.w;
        blockB1 += unpack_e4m3(b7.x) * x7.x;
        blockB1 += unpack_e4m3(b7.y) * x7.y;
        blockB1 += unpack_e4m3(b7.z) * x7.z;
        blockB1 += unpack_e4m3(b7.w) * x7.w;
        dot1a += blockB0 * scale1;
        dot1b += blockB1 * scale1;
    }

    float sum0 = simd_sum(dot0a + dot0b);
    float sum1 = simd_sum(dot1a + dot1b);
    uint64_t outputBase = (uint64_t)tokenIdx * outStride;
    // One SIMD group needs no barrier and no threadgroup memory, which is the shape
    // the narrow rows take.
    if (laneCount <= 32u) {
        if (lane == 0u) {
            outputVector[outputBase + row0] = sum0;
            if (hasSecond) {
                outputVector[outputBase + row1] = sum1;
            }
        }
        return;
    }
    if (laneInSimd == 0u) {
        uint32_t base = simdIdx * 2u;
        partials[base] = sum0;
        partials[base + 1u] = sum1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        float total0 = 0.0f;
        float total1 = 0.0f;
        for (uint32_t group = 0; group < simdCount; ++group) {
            total0 += partials[group * 2u];
            total1 += partials[group * 2u + 1u];
        }
        outputVector[outputBase + row0] = total0;
        if (hasSecond) {
            outputVector[outputBase + row1] = total1;
        }
    }
}

/// MSL Kernel: `dsv41_fp8_block32_gemv_rows` over a BLOCK of positions, from ONE
/// request for the weight row.
///
/// `dsv41_fp8_block32_gemv_rows` carries a token axis, so a prefill block of eight
/// positions is eight threadgroups per output row and each of them walks the same
/// 1.25-8 KB of weight. On the checkpoint's three large attention projections that
/// repetition IS the dense half: `#73` measured `attn.wq_b` at 3.03, `attn.wo_b` at
/// 3.07 and `attn.wo_a` at 2.71 ms/position at block width eight -- 58% of the dense
/// half -- and all three are flat between widths four and eight because every position
/// re-requests the same bytes (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #73").
///
/// Here the row's 32 weight bytes are read ONCE per block iteration and held in
/// registers while every position's activations are applied to them, so the weight is
/// requested once instead of `slotCount` times: `bf16_gemv_rows8`'s trade (one
/// accumulator per position against one weight read) in the FP8 block-scaled form.
/// The buffers are `dsv41_fp8_block32_gemv_rows`'s plus `slotCount` at 10, the dispatch
/// is one threadgroup per output row, and the output is `[slot][outDim]`.
///
/// IT LOSES, and the measurement is why it is not in the graph: at block width eight
/// the dense half's device time is 36.6 ms/position through this form against 15.1
/// through the per-(token, row) one, 2.42x worse and in both submission layouts, while
/// the per-position form's repetition is served by the caches in front of it. The
/// stages were never paying for the weight read; what they want is threadgroups, and
/// this form trades eight of them for one (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1
/// #73"). It stays as the baseline a probe measures: `enablesFP8SlotGemv` is the
/// opt-in, off in every production path.
kernel void dsv41_fp8_block32_gemv_rows_slots(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const float* inputVector [[buffer(2)]],
    device float* outputVector [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    constant uint32_t& inputRowStride [[buffer(8)]],
    constant uint32_t& outputRowStride [[buffer(9)]],
    constant uint32_t& slotCount [[buffer(10)]],
    threadgroup float* partials [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (inDim == 0u || outDim == 0u || row >= outDim || (inDim % 32u) != 0u) return;
    if (slotCount == 0u || slotCount > 8u) return;

    uint32_t blockCount = inDim / 32u;
    uint32_t scaleRowBase = (row / 32u) * blockCount;
    uint32_t inStride = inputRowStride != 0u ? inputRowStride : inDim;
    uint32_t outStride = outputRowStride != 0u ? outputRowStride : outDim;
    device const uchar* wRow = rawWeightBuffer + weightOffset + ((uint64_t)row * (uint64_t)inDim);
    device const uchar* sRow = rawScaleBuffer + scaleOffset + scaleRowBase;

    // One accumulator pair per position, indexed by a CONSTANT once the loop below is
    // unrolled: an array indexed by a runtime position would live in local memory and
    // this form would lose to the one it replaces.
    float dotLow[8];
    float dotHigh[8];
    #pragma unroll
    for (uint32_t p = 0u; p < 8u; ++p) {
        dotLow[p] = 0.0f;
        dotHigh[p] = 0.0f;
    }

    for (uint32_t block = lane; block < blockCount; block += laneCount) {
        uint32_t base = block * 32u;
        float blockScale = decode_e8m0_scale(sRow[block]);
        uchar4 w0 = *(device const uchar4*)(wRow + base);
        uchar4 w1 = *(device const uchar4*)(wRow + base + 4u);
        uchar4 w2 = *(device const uchar4*)(wRow + base + 8u);
        uchar4 w3 = *(device const uchar4*)(wRow + base + 12u);
        uchar4 w4 = *(device const uchar4*)(wRow + base + 16u);
        uchar4 w5 = *(device const uchar4*)(wRow + base + 20u);
        uchar4 w6 = *(device const uchar4*)(wRow + base + 24u);
        uchar4 w7 = *(device const uchar4*)(wRow + base + 28u);
        #pragma unroll
        for (uint32_t p = 0u; p < 8u; ++p) {
            if (p >= slotCount) continue;
            device const float* x = inputVector + ((uint64_t)p * (uint64_t)inStride) + base;
            float4 x0 = *(device const float4*)(x);
            float4 x1 = *(device const float4*)(x + 4u);
            float4 x2 = *(device const float4*)(x + 8u);
            float4 x3 = *(device const float4*)(x + 12u);
            float4 x4 = *(device const float4*)(x + 16u);
            float4 x5 = *(device const float4*)(x + 20u);
            float4 x6 = *(device const float4*)(x + 24u);
            float4 x7 = *(device const float4*)(x + 28u);
            // Two accumulators per position rather than one: the block loop is short
            // and a single dependent FMA chain is the defect `#17` paid for.
            float low = 0.0f;
            float high = 0.0f;
            low += unpack_e4m3(w0.x) * x0.x;
            low += unpack_e4m3(w0.y) * x0.y;
            low += unpack_e4m3(w0.z) * x0.z;
            low += unpack_e4m3(w0.w) * x0.w;
            low += unpack_e4m3(w1.x) * x1.x;
            low += unpack_e4m3(w1.y) * x1.y;
            low += unpack_e4m3(w1.z) * x1.z;
            low += unpack_e4m3(w1.w) * x1.w;
            low += unpack_e4m3(w2.x) * x2.x;
            low += unpack_e4m3(w2.y) * x2.y;
            low += unpack_e4m3(w2.z) * x2.z;
            low += unpack_e4m3(w2.w) * x2.w;
            low += unpack_e4m3(w3.x) * x3.x;
            low += unpack_e4m3(w3.y) * x3.y;
            low += unpack_e4m3(w3.z) * x3.z;
            low += unpack_e4m3(w3.w) * x3.w;
            high += unpack_e4m3(w4.x) * x4.x;
            high += unpack_e4m3(w4.y) * x4.y;
            high += unpack_e4m3(w4.z) * x4.z;
            high += unpack_e4m3(w4.w) * x4.w;
            high += unpack_e4m3(w5.x) * x5.x;
            high += unpack_e4m3(w5.y) * x5.y;
            high += unpack_e4m3(w5.z) * x5.z;
            high += unpack_e4m3(w5.w) * x5.w;
            high += unpack_e4m3(w6.x) * x6.x;
            high += unpack_e4m3(w6.y) * x6.y;
            high += unpack_e4m3(w6.z) * x6.z;
            high += unpack_e4m3(w6.w) * x6.w;
            high += unpack_e4m3(w7.x) * x7.x;
            high += unpack_e4m3(w7.y) * x7.y;
            high += unpack_e4m3(w7.z) * x7.z;
            high += unpack_e4m3(w7.w) * x7.w;
            dotLow[p] += low * blockScale;
            dotHigh[p] += high * blockScale;
        }
    }

    uint32_t simdCount = (laneCount + 31u) / 32u;
    #pragma unroll
    for (uint32_t p = 0u; p < 8u; ++p) {
        if (p >= slotCount) continue;
        float warpTotal = simd_sum(dotLow[p] + dotHigh[p]);
        // A 32-lane threadgroup is one SIMD group, so the reduction is complete and
        // the barrier below would be a full threadgroup sync for nothing.
        if (laneCount <= 32u) {
            if (lane == 0u) {
                outputVector[((uint64_t)p * outStride) + row] = warpTotal;
            }
        } else if (laneInSimd == 0u) {
            partials[p * 8u + simdIdx] = warpTotal;
        }
    }
    if (laneCount <= 32u) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        #pragma unroll
        for (uint32_t p = 0u; p < 8u; ++p) {
            if (p >= slotCount) continue;
            float total = 0.0f;
            for (uint32_t group = 0u; group < simdCount; ++group) {
                total += partials[p * 8u + group];
            }
            outputVector[((uint64_t)p * outStride) + row] = total;
        }
    }
}

/// MSL Kernel: MXFP4 GEMV (y = W_e2m1 * x, one E8M0 scale per 32 values).
/// Weight layout: [outDim][inDim/2] bytes (low nibble = even index),
/// scales [outDim][inDim/32] E8M0. Grid: (outDim, batchSize, 1).
kernel void dsv41_mxfp4_gemv(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const float* inputVector [[buffer(2)]],
    device float* outputVector [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    constant uint32_t& inputRowStride [[buffer(8)]],
    constant uint32_t& outputRowStride [[buffer(9)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint row = pos.x;
    uint tokenIdx = pos.y;
    if (row >= outDim || (inDim % 32u) != 0u) return;

    const uint32_t byteCount = inDim / 2u;
    const uint32_t scaleCount = inDim / 32u;
    uint32_t inStride = inputRowStride != 0u ? inputRowStride : inDim;
    uint32_t outStride = outputRowStride != 0u ? outputRowStride : outDim;
    device const uchar* wPtr = rawWeightBuffer + weightOffset + ((uint64_t)row * byteCount);
    device const uchar* sPtr = rawScaleBuffer + scaleOffset + ((uint64_t)row * scaleCount);
    device const float* xPtr = inputVector + ((uint64_t)tokenIdx * inStride);

    float total = 0.0f;
    for (uint32_t block = 0; block < scaleCount; ++block) {
        float blockScale = decode_e8m0_scale(sPtr[block]);
        uint32_t baseByte = block * 16u;      // 16 bytes hold 32 values
        uint32_t baseValue = block * 32u;
        float blockDot = 0.0f;
        for (uint32_t i = 0; i < 16; ++i) {
            uchar packed = wPtr[baseByte + i];
            blockDot += dsv41_unpack_e2m1(packed & 0x0F) * xPtr[baseValue + i * 2u];
            blockDot += dsv41_unpack_e2m1((packed >> 4) & 0x0F) * xPtr[baseValue + i * 2u + 1u];
        }
        total += blockDot * blockScale;
    }
    outputVector[((uint64_t)tokenIdx * outStride) + row] = total;
}

/// MSL Kernel: fused MXFP4 SwiGLU gate+up with the checkpoint's `swiglu_limit`.
/// Writes silu(min(gate, limit)) * clamp(up, -limit, limit) for one output row.
/// A non-positive limit disables the clamp.
kernel void dsv41_mxfp4_swiglu_gate_up(
    device const uchar* gateWeightBuffer [[buffer(0)]],
    device const uchar* gateScaleBuffer [[buffer(1)]],
    device const uchar* upWeightBuffer [[buffer(2)]],
    device const uchar* upScaleBuffer [[buffer(3)]],
    device const float* inputVector [[buffer(4)]],
    device float* outputVector [[buffer(5)]],
    constant uint64_t& gateWeightOffset [[buffer(6)]],
    constant uint64_t& gateScaleOffset [[buffer(7)]],
    constant uint64_t& upWeightOffset [[buffer(8)]],
    constant uint64_t& upScaleOffset [[buffer(9)]],
    constant uint32_t& inDim [[buffer(10)]],
    constant uint32_t& outDim [[buffer(11)]],
    constant float& swigluLimit [[buffer(12)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint row = pos.x;
    uint tokenIdx = pos.y;
    if (row >= outDim || (inDim % 32u) != 0u) return;

    const uint32_t byteCount = inDim / 2u;
    const uint32_t scaleCount = inDim / 32u;
    uint64_t rowByte = (uint64_t)row * byteCount;
    uint64_t rowScale = (uint64_t)row * scaleCount;

    device const uchar* gPtr = gateWeightBuffer + gateWeightOffset + rowByte;
    device const uchar* gsPtr = gateScaleBuffer + gateScaleOffset + rowScale;
    device const uchar* uPtr = upWeightBuffer + upWeightOffset + rowByte;
    device const uchar* usPtr = upScaleBuffer + upScaleOffset + rowScale;
    device const float* xPtr = inputVector + ((uint64_t)tokenIdx * inDim);

    float gate = 0.0f;
    float up = 0.0f;
    for (uint32_t block = 0; block < scaleCount; ++block) {
        float gScale = decode_e8m0_scale(gsPtr[block]);
        float uScale = decode_e8m0_scale(usPtr[block]);
        uint32_t baseByte = block * 16u;
        uint32_t baseValue = block * 32u;
        float gateDot = 0.0f;
        float upDot = 0.0f;
        for (uint32_t i = 0; i < 16; ++i) {
            uchar gPacked = gPtr[baseByte + i];
            uchar uPacked = uPtr[baseByte + i];
            float x0 = xPtr[baseValue + i * 2u];
            float x1 = xPtr[baseValue + i * 2u + 1u];
            gateDot += dsv41_unpack_e2m1(gPacked & 0x0F) * x0;
            gateDot += dsv41_unpack_e2m1((gPacked >> 4) & 0x0F) * x1;
            upDot += dsv41_unpack_e2m1(uPacked & 0x0F) * x0;
            upDot += dsv41_unpack_e2m1((uPacked >> 4) & 0x0F) * x1;
        }
        gate += gateDot * gScale;
        up += upDot * uScale;
    }
    if (swigluLimit > 0.0f) {
        gate = min(gate, swigluLimit);
        up = clamp(up, -swigluLimit, swigluLimit);
    }
    float siluGate = gate / (1.0f + exp(-gate));
    outputVector[((uint64_t)tokenIdx * outDim) + row] = siluGate * up;
}

/// MSL Kernel: weighted MXFP4 down-projection accumulate.
/// y += routingWeight * (W_e2m1 * activation), one expert per dispatch, so the
/// caller can fold the top-k experts into a single vector without a host round
/// trip per expert.
kernel void dsv41_mxfp4_down_accumulate(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const float* activationVector [[buffer(2)]],
    device float* outputVector [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    constant float& routingWeight [[buffer(8)]],
    uint row [[thread_position_in_grid]]
) {
    if (row >= outDim || (inDim % 32u) != 0u) return;

    const uint32_t byteCount = inDim / 2u;
    const uint32_t scaleCount = inDim / 32u;
    device const uchar* wPtr = rawWeightBuffer + weightOffset + ((uint64_t)row * byteCount);
    device const uchar* sPtr = rawScaleBuffer + scaleOffset + ((uint64_t)row * scaleCount);

    float total = 0.0f;
    for (uint32_t block = 0; block < scaleCount; ++block) {
        float blockScale = decode_e8m0_scale(sPtr[block]);
        uint32_t baseByte = block * 16u;
        uint32_t baseValue = block * 32u;
        float blockDot = 0.0f;
        for (uint32_t i = 0; i < 16; ++i) {
            uchar packed = wPtr[baseByte + i];
            blockDot += dsv41_unpack_e2m1(packed & 0x0F) * activationVector[baseValue + i * 2u];
            blockDot += dsv41_unpack_e2m1((packed >> 4) & 0x0F) * activationVector[baseValue + i * 2u + 1u];
        }
        total += blockDot * blockScale;
    }
    outputVector[row] += routingWeight * total;
}

/// MSL Kernel: fused MXFP4 SwiGLU gate+up, one threadgroup per output row.
///
/// `dsv41_mxfp4_swiglu_gate_up` gives a thread a whole row: 2,304 threads for the
/// published expert, each walking 160 blocks of 16 packed bytes. A warp's lanes are
/// then a full 2,560-byte row apart, so 32 lanes touch 32 sectors per 32 bytes of
/// weight requested, and the routed mixture — 6 experts x 2 matrices x 40 layers per
/// token, ~2.8 GB of MXFP4 — settles at ~53 GB/s where a coalesced FP8 GEMV of the
/// same shape measures 370 GB/s on this GPU (`Benchmarks/PERF_FINDINGS.md`,
/// "DSV4.1 #20").
///
/// Here a threadgroup owns one output row and lane `l` takes blocks `l, l + lanes,
/// ...`, so a warp reads 32 adjacent 16-byte blocks — one 512-byte window per step —
/// and the two dots reduce with a `simd_sum` each plus one lane-0 pass. Scaling,
/// `swiglu_limit`, `silu` and the product are unchanged, so this is the same
/// function with its parallelism moved.
///
/// Buffer indices match the one-thread form, so a caller swaps the pipeline and the
/// dispatch shape and nothing else. Grid: (outDim * batchSize, 1, 1) flat, with
/// `row = groupIdx % outDim` and the token `groupIdx / outDim`. `[[threadgroup(0)]]`
/// needs two floats per 32 lanes.
kernel void dsv41_mxfp4_swiglu_gate_up_rows(
    device const uchar* gateWeightBuffer [[buffer(0)]],
    device const uchar* gateScaleBuffer [[buffer(1)]],
    device const uchar* upWeightBuffer [[buffer(2)]],
    device const uchar* upScaleBuffer [[buffer(3)]],
    device const float* inputVector [[buffer(4)]],
    device float* outputVector [[buffer(5)]],
    constant uint64_t& gateWeightOffset [[buffer(6)]],
    constant uint64_t& gateScaleOffset [[buffer(7)]],
    constant uint64_t& upWeightOffset [[buffer(8)]],
    constant uint64_t& upScaleOffset [[buffer(9)]],
    constant uint32_t& inDim [[buffer(10)]],
    constant uint32_t& outDim [[buffer(11)]],
    constant float& swigluLimit [[buffer(12)]],
    threadgroup float* partials [[threadgroup(0)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (inDim == 0u || outDim == 0u || (inDim % 32u) != 0u) return;

    uint32_t row = groupIdx % outDim;
    uint32_t tokenIdx = groupIdx / outDim;
    uint32_t blockCount = inDim / 32u;
    uint64_t rowByte = (uint64_t)row * (inDim / 2u);
    uint64_t rowScale = (uint64_t)row * blockCount;

    device const uchar* gRow = gateWeightBuffer + gateWeightOffset + rowByte;
    device const uchar* gsRow = gateScaleBuffer + gateScaleOffset + rowScale;
    device const uchar* uRow = upWeightBuffer + upWeightOffset + rowByte;
    device const uchar* usRow = upScaleBuffer + upScaleOffset + rowScale;
    device const float* xRow = inputVector + ((uint64_t)tokenIdx * inDim);

    float gate0 = 0.0f;
    float gate1 = 0.0f;
    float up0 = 0.0f;
    float up1 = 0.0f;
    for (uint32_t block = lane; block < blockCount; block += laneCount) {
        float gScale = decode_e8m0_scale(gsRow[block]);
        float uScale = decode_e8m0_scale(usRow[block]);
        uint32_t baseByte = block * 16u;
        uint32_t baseValue = block * 32u;
        device const float* x = xRow + baseValue;
        uchar4 g0 = *(device const uchar4*)(gRow + baseByte);
        uchar4 g1 = *(device const uchar4*)(gRow + baseByte + 4u);
        uchar4 g2 = *(device const uchar4*)(gRow + baseByte + 8u);
        uchar4 g3 = *(device const uchar4*)(gRow + baseByte + 12u);
        uchar4 u0 = *(device const uchar4*)(uRow + baseByte);
        uchar4 u1 = *(device const uchar4*)(uRow + baseByte + 4u);
        uchar4 u2 = *(device const uchar4*)(uRow + baseByte + 8u);
        uchar4 u3 = *(device const uchar4*)(uRow + baseByte + 12u);
        // Two accumulator pairs per matrix: the 32 products of a block are a
        // dependent chain in one register otherwise, which is the defect the
        // attention dot paid for ("DSV4.1 #17").
        float gateA = 0.0f;
        float gateB = 0.0f;
        float upA = 0.0f;
        float upB = 0.0f;
        gateA += dsv41_unpack_e2m1(g0.x & 0x0F) * x[0];
        gateB += dsv41_unpack_e2m1((g0.x >> 4) & 0x0F) * x[1];
        upA += dsv41_unpack_e2m1(u0.x & 0x0F) * x[0];
        upB += dsv41_unpack_e2m1((u0.x >> 4) & 0x0F) * x[1];
        gateA += dsv41_unpack_e2m1(g0.y & 0x0F) * x[2];
        gateB += dsv41_unpack_e2m1((g0.y >> 4) & 0x0F) * x[3];
        upA += dsv41_unpack_e2m1(u0.y & 0x0F) * x[2];
        upB += dsv41_unpack_e2m1((u0.y >> 4) & 0x0F) * x[3];
        gateA += dsv41_unpack_e2m1(g0.z & 0x0F) * x[4];
        gateB += dsv41_unpack_e2m1((g0.z >> 4) & 0x0F) * x[5];
        upA += dsv41_unpack_e2m1(u0.z & 0x0F) * x[4];
        upB += dsv41_unpack_e2m1((u0.z >> 4) & 0x0F) * x[5];
        gateA += dsv41_unpack_e2m1(g0.w & 0x0F) * x[6];
        gateB += dsv41_unpack_e2m1((g0.w >> 4) & 0x0F) * x[7];
        upA += dsv41_unpack_e2m1(u0.w & 0x0F) * x[6];
        upB += dsv41_unpack_e2m1((u0.w >> 4) & 0x0F) * x[7];
        gateA += dsv41_unpack_e2m1(g1.x & 0x0F) * x[8];
        gateB += dsv41_unpack_e2m1((g1.x >> 4) & 0x0F) * x[9];
        upA += dsv41_unpack_e2m1(u1.x & 0x0F) * x[8];
        upB += dsv41_unpack_e2m1((u1.x >> 4) & 0x0F) * x[9];
        gateA += dsv41_unpack_e2m1(g1.y & 0x0F) * x[10];
        gateB += dsv41_unpack_e2m1((g1.y >> 4) & 0x0F) * x[11];
        upA += dsv41_unpack_e2m1(u1.y & 0x0F) * x[10];
        upB += dsv41_unpack_e2m1((u1.y >> 4) & 0x0F) * x[11];
        gateA += dsv41_unpack_e2m1(g1.z & 0x0F) * x[12];
        gateB += dsv41_unpack_e2m1((g1.z >> 4) & 0x0F) * x[13];
        upA += dsv41_unpack_e2m1(u1.z & 0x0F) * x[12];
        upB += dsv41_unpack_e2m1((u1.z >> 4) & 0x0F) * x[13];
        gateA += dsv41_unpack_e2m1(g1.w & 0x0F) * x[14];
        gateB += dsv41_unpack_e2m1((g1.w >> 4) & 0x0F) * x[15];
        upA += dsv41_unpack_e2m1(u1.w & 0x0F) * x[14];
        upB += dsv41_unpack_e2m1((u1.w >> 4) & 0x0F) * x[15];
        gateA += dsv41_unpack_e2m1(g2.x & 0x0F) * x[16];
        gateB += dsv41_unpack_e2m1((g2.x >> 4) & 0x0F) * x[17];
        upA += dsv41_unpack_e2m1(u2.x & 0x0F) * x[16];
        upB += dsv41_unpack_e2m1((u2.x >> 4) & 0x0F) * x[17];
        gateA += dsv41_unpack_e2m1(g2.y & 0x0F) * x[18];
        gateB += dsv41_unpack_e2m1((g2.y >> 4) & 0x0F) * x[19];
        upA += dsv41_unpack_e2m1(u2.y & 0x0F) * x[18];
        upB += dsv41_unpack_e2m1((u2.y >> 4) & 0x0F) * x[19];
        gateA += dsv41_unpack_e2m1(g2.z & 0x0F) * x[20];
        gateB += dsv41_unpack_e2m1((g2.z >> 4) & 0x0F) * x[21];
        upA += dsv41_unpack_e2m1(u2.z & 0x0F) * x[20];
        upB += dsv41_unpack_e2m1((u2.z >> 4) & 0x0F) * x[21];
        gateA += dsv41_unpack_e2m1(g2.w & 0x0F) * x[22];
        gateB += dsv41_unpack_e2m1((g2.w >> 4) & 0x0F) * x[23];
        upA += dsv41_unpack_e2m1(u2.w & 0x0F) * x[22];
        upB += dsv41_unpack_e2m1((u2.w >> 4) & 0x0F) * x[23];
        gateA += dsv41_unpack_e2m1(g3.x & 0x0F) * x[24];
        gateB += dsv41_unpack_e2m1((g3.x >> 4) & 0x0F) * x[25];
        upA += dsv41_unpack_e2m1(u3.x & 0x0F) * x[24];
        upB += dsv41_unpack_e2m1((u3.x >> 4) & 0x0F) * x[25];
        gateA += dsv41_unpack_e2m1(g3.y & 0x0F) * x[26];
        gateB += dsv41_unpack_e2m1((g3.y >> 4) & 0x0F) * x[27];
        upA += dsv41_unpack_e2m1(u3.y & 0x0F) * x[26];
        upB += dsv41_unpack_e2m1((u3.y >> 4) & 0x0F) * x[27];
        gateA += dsv41_unpack_e2m1(g3.z & 0x0F) * x[28];
        gateB += dsv41_unpack_e2m1((g3.z >> 4) & 0x0F) * x[29];
        upA += dsv41_unpack_e2m1(u3.z & 0x0F) * x[28];
        upB += dsv41_unpack_e2m1((u3.z >> 4) & 0x0F) * x[29];
        gateA += dsv41_unpack_e2m1(g3.w & 0x0F) * x[30];
        gateB += dsv41_unpack_e2m1((g3.w >> 4) & 0x0F) * x[31];
        upA += dsv41_unpack_e2m1(u3.w & 0x0F) * x[30];
        upB += dsv41_unpack_e2m1((u3.w >> 4) & 0x0F) * x[31];
        gate0 += gateA * gScale;
        gate1 += gateB * gScale;
        up0 += upA * uScale;
        up1 += upB * uScale;
    }

    float gateTotal = simd_sum(gate0 + gate1);
    float upTotal = simd_sum(up0 + up1);
    if (laneCount <= 32u) {
        if (lane == 0u) {
            float gate = gateTotal;
            float up = upTotal;
            if (swigluLimit > 0.0f) {
                gate = min(gate, swigluLimit);
                up = clamp(up, -swigluLimit, swigluLimit);
            }
            outputVector[((uint64_t)tokenIdx * outDim) + row] = (gate / (1.0f + exp(-gate))) * up;
        }
        return;
    }
    if (laneInSimd == 0u) {
        partials[simdIdx * 2u] = gateTotal;
        partials[simdIdx * 2u + 1u] = upTotal;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        float gate = 0.0f;
        float up = 0.0f;
        for (uint32_t group = 0; group < simdCount; ++group) {
            gate += partials[group * 2u];
            up += partials[group * 2u + 1u];
        }
        if (swigluLimit > 0.0f) {
            gate = min(gate, swigluLimit);
            up = clamp(up, -swigluLimit, swigluLimit);
        }
        outputVector[((uint64_t)tokenIdx * outDim) + row] = (gate / (1.0f + exp(-gate))) * up;
    }
}

/// MSL Kernel: weighted MXFP4 down-projection accumulate, one threadgroup per row.
///
/// The same move as `dsv41_mxfp4_swiglu_gate_up_rows`: lane `l` covers blocks
/// `l, l + lanes, ...` of a 72-block row, so a warp reads adjacent 16-byte blocks,
/// and lane 0 adds the reduced total into the output row exactly as the one-thread
/// form does (`output[row] += routingWeight * total`). One threadgroup per row also
/// keeps the accumulate safe: every row is written by exactly one lane per dispatch,
/// and dispatches are ordered by the caller's buffer barriers.
///
/// Buffer indices match `dsv41_mxfp4_down_accumulate`. `[[threadgroup(0)]]` needs
/// one float per 32 lanes.
kernel void dsv41_mxfp4_down_accumulate_rows(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const float* activationVector [[buffer(2)]],
    device float* outputVector [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    constant float& routingWeight [[buffer(8)]],
    threadgroup float* partials [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (inDim == 0u || outDim == 0u || row >= outDim || (inDim % 32u) != 0u) return;

    uint32_t blockCount = inDim / 32u;
    device const uchar* wRow = rawWeightBuffer + weightOffset
        + ((uint64_t)row * (inDim / 2u));
    device const uchar* sRow = rawScaleBuffer + scaleOffset + ((uint64_t)row * blockCount);

    float dot0 = 0.0f;
    float dot1 = 0.0f;
    for (uint32_t block = lane; block < blockCount; block += laneCount) {
        float blockScale = decode_e8m0_scale(sRow[block]);
        uint32_t baseByte = block * 16u;
        uint32_t baseValue = block * 32u;
        device const float* x = activationVector + baseValue;
        uchar4 w0 = *(device const uchar4*)(wRow + baseByte);
        uchar4 w1 = *(device const uchar4*)(wRow + baseByte + 4u);
        uchar4 w2 = *(device const uchar4*)(wRow + baseByte + 8u);
        uchar4 w3 = *(device const uchar4*)(wRow + baseByte + 12u);
        float low = 0.0f;
        float high = 0.0f;
        low += dsv41_unpack_e2m1(w0.x & 0x0F) * x[0];
        high += dsv41_unpack_e2m1((w0.x >> 4) & 0x0F) * x[1];
        low += dsv41_unpack_e2m1(w0.y & 0x0F) * x[2];
        high += dsv41_unpack_e2m1((w0.y >> 4) & 0x0F) * x[3];
        low += dsv41_unpack_e2m1(w0.z & 0x0F) * x[4];
        high += dsv41_unpack_e2m1((w0.z >> 4) & 0x0F) * x[5];
        low += dsv41_unpack_e2m1(w0.w & 0x0F) * x[6];
        high += dsv41_unpack_e2m1((w0.w >> 4) & 0x0F) * x[7];
        low += dsv41_unpack_e2m1(w1.x & 0x0F) * x[8];
        high += dsv41_unpack_e2m1((w1.x >> 4) & 0x0F) * x[9];
        low += dsv41_unpack_e2m1(w1.y & 0x0F) * x[10];
        high += dsv41_unpack_e2m1((w1.y >> 4) & 0x0F) * x[11];
        low += dsv41_unpack_e2m1(w1.z & 0x0F) * x[12];
        high += dsv41_unpack_e2m1((w1.z >> 4) & 0x0F) * x[13];
        low += dsv41_unpack_e2m1(w1.w & 0x0F) * x[14];
        high += dsv41_unpack_e2m1((w1.w >> 4) & 0x0F) * x[15];
        low += dsv41_unpack_e2m1(w2.x & 0x0F) * x[16];
        high += dsv41_unpack_e2m1((w2.x >> 4) & 0x0F) * x[17];
        low += dsv41_unpack_e2m1(w2.y & 0x0F) * x[18];
        high += dsv41_unpack_e2m1((w2.y >> 4) & 0x0F) * x[19];
        low += dsv41_unpack_e2m1(w2.z & 0x0F) * x[20];
        high += dsv41_unpack_e2m1((w2.z >> 4) & 0x0F) * x[21];
        low += dsv41_unpack_e2m1(w2.w & 0x0F) * x[22];
        high += dsv41_unpack_e2m1((w2.w >> 4) & 0x0F) * x[23];
        low += dsv41_unpack_e2m1(w3.x & 0x0F) * x[24];
        high += dsv41_unpack_e2m1((w3.x >> 4) & 0x0F) * x[25];
        low += dsv41_unpack_e2m1(w3.y & 0x0F) * x[26];
        high += dsv41_unpack_e2m1((w3.y >> 4) & 0x0F) * x[27];
        low += dsv41_unpack_e2m1(w3.z & 0x0F) * x[28];
        high += dsv41_unpack_e2m1((w3.z >> 4) & 0x0F) * x[29];
        low += dsv41_unpack_e2m1(w3.w & 0x0F) * x[30];
        high += dsv41_unpack_e2m1((w3.w >> 4) & 0x0F) * x[31];
        dot0 += low * blockScale;
        dot1 += high * blockScale;
    }

    float warpTotal = simd_sum(dot0 + dot1);
    if (laneCount <= 32u) {
        if (lane == 0u) outputVector[row] += routingWeight * warpTotal;
        return;
    }
    if (laneInSimd == 0u) partials[simdIdx] = warpTotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        float total = 0.0f;
        for (uint32_t group = 0; group < simdCount; ++group) {
            total += partials[group];
        }
        outputVector[row] += routingWeight * total;
    }
}

/// MSL Kernel: dequantizes streamed Engram table rows (E4M3 + one E8M0 per 32)
/// into FP32 so the existing bf16/f32 GEMV kernels can consume them.
/// Input rows are contiguous: [headDim] values then [headDim/32] scale bytes.
kernel void dsv41_engram_dequant_rows(
    device const uchar* rawRowBuffer [[buffer(0)]],
    device float* outputRows [[buffer(1)]],
    constant uint32_t& rowCount [[buffer(2)]],
    constant uint32_t& headDim [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint dim = pos.x;
    uint row = pos.y;
    if (row >= rowCount || dim >= headDim) return;

    uint32_t valueBytes = headDim;
    uint32_t scaleCount = (headDim + 31u) / 32u;
    device const uchar* rowPtr = rawRowBuffer + (uint64_t)row * (valueBytes + scaleCount);

    uint32_t scaleIdx = dim / 32u;
    float scale = decode_e8m0_scale(rowPtr[valueBytes + scaleIdx]);
    outputRows[(uint64_t)row * headDim + dim] = unpack_e4m3(rowPtr[dim]) * scale;
}

/// MSL Kernel: the Engram write, `Engram.forward`'s gate and residual add.
///
/// The retrieved rows have already become one key per hyper-connection copy
/// followed by one shared value (`kv = wkv(rows.flatten(-2))`). Each copy of the
/// residual stream is gated by how well it matches its OWN key and the gate
/// multiplies the value every copy shares:
///
///   score = dot(stream, key * w) * rstd(stream) * rstd(key) * dim^-0.5
///   gate  = sigmoid(copysign(sqrt(max(|score|, 1e-6)), score))
///   stream += gate * value
///
/// The signed square root before the sigmoid is the training kernel's, not a
/// plain sigmoid of the score: it compresses the magnitude and keeps the sign,
/// so a stream that matches its key in the wrong direction is not gated in.
///
/// One threadgroup per copy, because the score is a reduction over `dim` before
/// the write pass can run. `streamBuffer` is updated in place: the residual is
/// the layer's, and nothing else reads the copy being written.
kernel void dsv41_engram_gate_f32(
    device float* streamBuffer [[buffer(0)]],           // [mult * dim], in place
    device const float* kvBuffer [[buffer(1)]],        // [(mult + 1) * dim]
    device const float* queryWeight [[buffer(2)]],     // [mult * dim] or null
    device const float* keyWeight [[buffer(3)]],       // [mult * dim] or null
    device float* gateBuffer [[buffer(4)]],            // [mult] or null
    constant uint32_t& dim [[buffer(5)]],
    constant uint32_t& mult [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    threadgroup float* sharedWarpSums [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint copy [[threadgroup_position_in_grid]]
) {
    if (dim == 0 || mult == 0 || copy >= mult) return;

    device float* stream = streamBuffer + (uint64_t)copy * (uint64_t)dim;
    device const float* key = kvBuffer + (uint64_t)copy * (uint64_t)dim;
    device const float* value = kvBuffer + (uint64_t)mult * (uint64_t)dim;
    uint64_t weightBase = (uint64_t)copy * (uint64_t)dim;
    bool hasWeight = queryWeight != nullptr && keyWeight != nullptr;

    // Normalized per (token, copy) over `dim`, never jointly over the copies.
    float localStream = 0.0f;
    float localKey = 0.0f;
    float localDot = 0.0f;
    for (uint32_t i = tid; i < dim; i += tgSize) {
        float hidden = stream[i];
        float k = key[i];
        float weight = hasWeight ? queryWeight[weightBase + i] * keyWeight[weightBase + i] : 1.0f;
        localStream += hidden * hidden;
        localKey += k * k;
        localDot += hidden * weight * k;
    }
    float streamSquares = threadgroup_reduce_sum(localStream, sharedWarpSums, tid, tgSize);
    float keySquares = threadgroup_reduce_sum(localKey, sharedWarpSums, tid, tgSize);
    float dot = threadgroup_reduce_sum(localDot, sharedWarpSums, tid, tgSize);

    float streamRstd = rsqrt(streamSquares / (float)dim + eps);
    float keyRstd = rsqrt(keySquares / (float)dim + eps);
    float score = dot * streamRstd * keyRstd * rsqrt((float)dim);
    float magnitude = max(fabs(score), 1e-6f);
    float gate = 1.0f / (1.0f + exp(-copysign(sqrt(magnitude), score)));
    if (gateBuffer != nullptr) gateBuffer[copy] = gate;

    for (uint32_t i = tid; i < dim; i += tgSize) {
        stream[i] += gate * value[i];
    }
}

/// MSL Kernel: `destination = source` over `count` FP32 values. Used to carry a
/// sub-layer's `pre` mix forward without a second dispatch shape per sub-layer.
kernel void dsv41_copy_f32(
    device const float* source [[buffer(0)]],
    device float* destination [[buffer(1)]],
    constant uint32_t& count [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < count) destination[i] = source[i];
}

/// The Sinkhorn schedule, in place, exactly as `hc_split_sinkhorn_kernel` runs it:
/// one row softmax, `+eps`, ONE column normalization, then `iterations - 1` rounds
/// of row-then-column, every divisor `(sum + eps)`. Shared by the kernel that
/// normalizes a matrix the caller already has and the one that splits the mHC
/// logits, so the schedule exists once.
inline void dsv41_hc_sinkhorn_into(
    device float* matrix,
    uint n,
    uint iterations,
    float epsilon
) {
    // Row softmax. The max is subtracted per ROW so a large logit cannot overflow
    // to infinity (every later sum would be `inf`), and so a row far below the
    // block's max does not underflow to a zero sum.
    for (uint r = 0; r < n; ++r) {
        float rowMax = -1e30f;
        for (uint c = 0; c < n; ++c) rowMax = max(rowMax, matrix[r * n + c]);
        float sum = 0.0f;
        for (uint c = 0; c < n; ++c) {
            float value = exp(matrix[r * n + c] - rowMax);
            matrix[r * n + c] = value;
            sum += value;
        }
        float inverse = sum > 0.0f ? 1.0f / sum : 0.0f;
        for (uint c = 0; c < n; ++c) matrix[r * n + c] *= inverse;
    }
    for (uint i = 0; i < n * n; ++i) matrix[i] += epsilon;
    if (iterations == 0) return;

    for (uint c = 0; c < n; ++c) {
        float sum = 0.0f;
        for (uint r = 0; r < n; ++r) sum += matrix[r * n + c];
        float inverse = 1.0f / (sum + epsilon);
        for (uint r = 0; r < n; ++r) matrix[r * n + c] *= inverse;
    }
    for (uint iteration = 1; iteration < iterations; ++iteration) {
        for (uint r = 0; r < n; ++r) {
            float sum = 0.0f;
            for (uint c = 0; c < n; ++c) sum += matrix[r * n + c];
            float inverse = 1.0f / (sum + epsilon);
            for (uint c = 0; c < n; ++c) matrix[r * n + c] *= inverse;
        }
        for (uint c = 0; c < n; ++c) {
            float sum = 0.0f;
            for (uint r = 0; r < n; ++r) sum += matrix[r * n + c];
            float inverse = 1.0f / (sum + epsilon);
            for (uint r = 0; r < n; ++r) matrix[r * n + c] *= inverse;
        }
    }
}

/// MSL Kernel: Sinkhorn normalization of an existing `n x n` block, in place on
/// `outputMatrix` (which is seeded from `logits` first). Same schedule as the
/// split above; see `dsv41_hc_sinkhorn_into`.
kernel void dsv41_hc_sinkhorn(
    device const float* logits [[buffer(0)]],
    device float* outputMatrix [[buffer(1)]],
    constant uint32_t& dimension [[buffer(2)]],
    constant uint32_t& iterations [[buffer(3)]],
    constant float& epsilon [[buffer(4)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0) return;
    uint n = dimension;
    if (n == 0 || n > 16) return;
    for (uint i = 0; i < n * n; ++i) outputMatrix[i] = logits[i];
    dsv41_hc_sinkhorn_into(outputMatrix, n, iterations, epsilon);
}

/// MSL Kernel: the mHC coefficient projection.
///
/// `hc_*_fn` is `[outDim][mult * dim]` FP32 (24 x 20480 on the published
/// checkpoint), applied to the FLATTENED stack and scaled by
/// `rsqrt(mean(x^2) + norm_eps)` — one statistic per position, over the whole
/// stack. The RMS is recomputed per row rather than staged: `outDim` is 24, so the
/// extra pass costs less than the barrier a shared reduction would need.
/// Grid: (outDim, 1, 1).
///
/// The weight arrives as raw BYTES and is cast here: `weightOffset` is the tensor's
/// byte offset inside its shard, and advancing a `float*` by it reads four times
/// too far. Every other projection kernel takes a `uchar*` for exactly this reason,
/// and a test that binds the weight at offset 0 cannot see the difference.
/// Grid: (outDim, slots, 1) — one row of the projection per thread, and one SLOT
/// per grid row. A block of positions projects every slot in one dispatch instead
/// of one dispatch per position; `slots` is 1 for a decode step, so the walk is the
/// same kernel with a grid one row tall.
kernel void dsv41_hc_project_f32(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const float* streamBuffer [[buffer(1)]],
    device float* logitsBuffer [[buffer(2)]],
    constant uint64_t& weightOffset [[buffer(3)]],
    constant float& normEpsilon [[buffer(4)]],
    constant uint32_t& width [[buffer(5)]],
    constant uint32_t& outDim [[buffer(6)]],
    constant uint32_t& slotCount [[buffer(7)]],
    threadgroup float* partials [[threadgroup(0)]],  // [32] squares, then [32] dots
    // The grid is flat because the built-in attributes of a kernel are either all
    // scalar or all vector, and the lane indices below are scalars.
    uint groupIdx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (outDim == 0 || width == 0) return;
    uint row = groupIdx % outDim;
    uint slot = groupIdx / outDim;
    if (slot >= slotCount) return;
    device const float* wPtr = (device const float*)(rawWeightBuffer + weightOffset)
        + (uint64_t)row * width;
    // Every per-slot vector is `width` wide, so the slot is an offset rather than a
    // separate binding.
    device const float* stream = streamBuffer + (uint64_t)slot * width;
    device float* logits = logitsBuffer + (uint64_t)slot * outDim;

    // One pass over the stream for both operands: the RMS statistic and the dot
    // product want the same values, and the reduction is what there is to
    // parallelize — the row count is `(2 + mult) * mult`, 24 on the published
    // checkpoint, so a thread per row left every position on one warp.
    float sumSquares = 0.0f;
    float total = 0.0f;
    for (uint32_t i = lane; i < width; i += laneCount) {
        float value = stream[i];
        sumSquares += value * value;
        total += wPtr[i] * value;
    }
    float warpSquares = simd_sum(sumSquares);
    float warpTotal = simd_sum(total);
    if (laneInSimd == 0) {
        partials[simdIdx] = warpSquares;
        partials[32 + simdIdx] = warpTotal;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        float squares = 0.0f;
        float sum = 0.0f;
        for (uint32_t group = 0; group < simdCount; ++group) {
            squares += partials[group];
            sum += partials[32 + group];
        }
        logits[row] = sum * rsqrt(squares / (float)width + normEpsilon);
    }
}

/// MSL Kernel: the mHC coefficient projection with four independent accumulator
/// pairs, and the form a decode step ships.
///
/// Same bindings and grid as `dsv41_hc_project_f32`, so a caller swaps the
/// pipeline and nothing else. The difference is the reduction's shape: the
/// original walks the row with ONE dependent pair of chains (`sumSquares +=`,
/// `total +=`), so at a WALK's occupancy — the grid is `(2 + mult) * mult` = 24
/// threadgroups, one per logit — there are ~192 warps and each has one load in
/// flight. That is 24 KB in flight, which against a ~1 us cold DRAM latency is
/// 24 GB/s, and `#60` measured the stage at 19.
///
/// Four chains give four loads per lane, and a block of positions (192
/// threadgroups) is already covered by the lanes alone. `#17` measured the same
/// lesson on the attention kernel (0.820 -> 0.299 ms, 2.74x) and the coalesced
/// FP8 fused pair carries two chains for it (`#20`). No vector loads: the
/// checkpoint's `hc_ffn_fn` starts at a shard offset of 12 mod 16, so a `float4`
/// read is not safe here and the four chains are what buys the memory-level
/// parallelism instead.
kernel void dsv41_hc_project_f32_x4(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const float* streamBuffer [[buffer(1)]],
    device float* logitsBuffer [[buffer(2)]],
    constant uint64_t& weightOffset [[buffer(3)]],
    constant float& normEpsilon [[buffer(4)]],
    constant uint32_t& width [[buffer(5)]],
    constant uint32_t& outDim [[buffer(6)]],
    constant uint32_t& slotCount [[buffer(7)]],
    threadgroup float* partials [[threadgroup(0)]],  // [32] squares, then [32] dots
    uint groupIdx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (outDim == 0 || width == 0) return;
    uint row = groupIdx % outDim;
    uint slot = groupIdx / outDim;
    if (slot >= slotCount) return;
    device const float* wPtr = (device const float*)(rawWeightBuffer + weightOffset)
        + (uint64_t)row * width;
    device const float* stream = streamBuffer + (uint64_t)slot * width;
    device float* logits = logitsBuffer + (uint64_t)slot * outDim;

    float squares0 = 0.0f, squares1 = 0.0f, squares2 = 0.0f, squares3 = 0.0f;
    float total0 = 0.0f, total1 = 0.0f, total2 = 0.0f, total3 = 0.0f;
    uint32_t stride = laneCount * 4u;
    uint32_t i = lane;
    for (; i + 3u * laneCount < width; i += stride) {
        float value0 = stream[i];
        float value1 = stream[i + laneCount];
        float value2 = stream[i + 2u * laneCount];
        float value3 = stream[i + 3u * laneCount];
        squares0 += value0 * value0;
        squares1 += value1 * value1;
        squares2 += value2 * value2;
        squares3 += value3 * value3;
        total0 += wPtr[i] * value0;
        total1 += wPtr[i + laneCount] * value1;
        total2 += wPtr[i + 2u * laneCount] * value2;
        total3 += wPtr[i + 3u * laneCount] * value3;
    }
    // The residual row: fewer than four lane-strides left, still one chain because
    // there is one value per lane at most.
    for (; i < width; i += laneCount) {
        float value = stream[i];
        squares0 += value * value;
        total0 += wPtr[i] * value;
    }
    float sumSquares = (squares0 + squares1) + (squares2 + squares3);
    float total = (total0 + total1) + (total2 + total3);
    float warpSquares = simd_sum(sumSquares);
    float warpTotal = simd_sum(total);
    if (laneInSimd == 0) {
        partials[simdIdx] = warpSquares;
        partials[32 + simdIdx] = warpTotal;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        float squares = 0.0f;
        float sum = 0.0f;
        for (uint32_t group = 0; group < simdCount; ++group) {
            squares += partials[group];
            sum += partials[32 + group];
        }
        logits[row] = sum * rsqrt(squares / (float)width + normEpsilon);
    }
}

/// MSL Kernel: the mHC split — `(2 + mult) * mult` logits to `pre`, `post` and
/// `comb`.
///
/// One thread runs the whole split: `mult` is at most `hc_mult` (4 on the published
/// checkpoint) and the Sinkhorn schedule is serial, so the coordination a parallel
/// version would need costs more than the loop.
/// Grid: (slots, 1, 1) — one thread per position, each running its own Sinkhorn.
///
/// The schedule is serial and `mult` is at most 16, so a thread's chain cannot be
/// split, but a BLOCK of positions can run its chains side by side instead of one
/// dispatch per position: the chains are independent, and the grid is what makes
/// them concurrent.
kernel void dsv41_hc_split_f32(
    device const float* logits [[buffer(0)]],
    device const float* scaleBuffer [[buffer(1)]],   // [3]
    device const float* baseBuffer [[buffer(2)]],    // [(2 + mult) * mult]
    device float* preBuffer [[buffer(3)]],           // [slots][mult]
    device float* postBuffer [[buffer(4)]],          // [slots][mult]
    device float* combBuffer [[buffer(5)]],          // [slots][mult * mult]
    constant uint32_t& mult [[buffer(6)]],
    constant uint32_t& iterations [[buffer(7)]],
    constant float& epsilon [[buffer(8)]],
    constant uint32_t& slotCount [[buffer(9)]],
    uint slot [[thread_position_in_grid]]
) {
    if (slot >= slotCount) return;
    uint n = mult;
    if (n == 0 || n > 16) return;
    uint mixCount = (2 + n) * n;
    device const float* slotLogits = logits + (uint64_t)slot * mixCount;
    device float* pre = preBuffer + (uint64_t)slot * n;
    device float* post = postBuffer + (uint64_t)slot * n;
    device float* comb = combBuffer + (uint64_t)slot * n * n;

    for (uint copy = 0; copy < n; ++copy) {
        float preValue = slotLogits[copy] * scaleBuffer[0] + baseBuffer[copy];
        pre[copy] = 1.0f / (1.0f + exp(-preValue)) + epsilon;
        float postValue = slotLogits[n + copy] * scaleBuffer[1] + baseBuffer[n + copy];
        post[copy] = 2.0f * (1.0f / (1.0f + exp(-postValue)));
    }
    uint base = 2 * n;
    for (uint i = 0; i < n * n; ++i) {
        comb[i] = slotLogits[base + i] * scaleBuffer[2] + baseBuffer[base + i];
    }
    dsv41_hc_sinkhorn_into(comb, n, iterations, epsilon);
}

/// The 4x4 Sinkhorn schedule of `dsv41_hc_sinkhorn_into`, on a REGISTER-resident
/// matrix.
///
/// Every sum is folded in the general helper's order, so this computes the same
/// coefficients; measured against the device-memory kernel at the checkpoint's 20
/// iterations the two agree to within ONE ulp of a float (the seed's product+add
/// rounds once in a register where a store rounds it twice), and the schedule is
/// contractive. What changes is where the matrix lives: `hc_mult` is 4 on the
/// published checkpoint, so the schedule is 1 seed pass + 1 column pass + 19
/// row/column rounds = ~160 passes over 16 values. On a `device float*` those are
/// dependent 4-byte loads and stores on ONE thread: 3.0 us per iteration, 59 us for
/// the schedule, 9.7% of a decode's device time (`Benchmarks/PERF_FINDINGS.md`,
/// "DSV4.1 #62").
inline void dsv41_hc_sinkhorn4(thread float m[16], uint iterations, float epsilon) {
    for (uint r = 0; r < 4; ++r) {
        uint b = r * 4;
        float rowMax = -1e30f;
        rowMax = max(rowMax, m[b]);
        rowMax = max(rowMax, m[b + 1]);
        rowMax = max(rowMax, m[b + 2]);
        rowMax = max(rowMax, m[b + 3]);
        float v0 = exp(m[b] - rowMax);
        float v1 = exp(m[b + 1] - rowMax);
        float v2 = exp(m[b + 2] - rowMax);
        float v3 = exp(m[b + 3] - rowMax);
        float sum = ((v0 + v1) + v2) + v3;
        float inverse = sum > 0.0f ? 1.0f / sum : 0.0f;
        m[b] = v0 * inverse;
        m[b + 1] = v1 * inverse;
        m[b + 2] = v2 * inverse;
        m[b + 3] = v3 * inverse;
    }
    for (uint i = 0; i < 16; ++i) m[i] += epsilon;
    if (iterations == 0) return;

    for (uint c = 0; c < 4; ++c) {
        float sum = ((m[c] + m[4 + c]) + m[8 + c]) + m[12 + c];
        float inverse = 1.0f / (sum + epsilon);
        m[c] *= inverse;
        m[4 + c] *= inverse;
        m[8 + c] *= inverse;
        m[12 + c] *= inverse;
    }
    for (uint iteration = 1; iteration < iterations; ++iteration) {
        for (uint r = 0; r < 4; ++r) {
            uint b = r * 4;
            float sum = ((m[b] + m[b + 1]) + m[b + 2]) + m[b + 3];
            float inverse = 1.0f / (sum + epsilon);
            m[b] *= inverse;
            m[b + 1] *= inverse;
            m[b + 2] *= inverse;
            m[b + 3] *= inverse;
        }
        for (uint c = 0; c < 4; ++c) {
            float sum = ((m[c] + m[4 + c]) + m[8 + c]) + m[12 + c];
            float inverse = 1.0f / (sum + epsilon);
            m[c] *= inverse;
            m[4 + c] *= inverse;
            m[8 + c] *= inverse;
            m[12 + c] *= inverse;
        }
    }
}

/// MSL Kernel: the mHC split with the Sinkhorn held in registers, which is the
/// form a decode step ships.
///
/// Same bindings, grid and arithmetic as `dsv41_hc_split_f32`; the only difference
/// is the `mult == 4` path, which is a single ulp from the device-memory schedule
/// (`dsv41_hc_sinkhorn4` says why) and 10-30x cheaper because the matrix stops
/// making a round trip to device memory per normalization pass. A checkpoint with
/// another `hc_mult` takes the general helper unchanged.
kernel void dsv41_hc_split_f32_regs(
    device const float* logits [[buffer(0)]],
    device const float* scaleBuffer [[buffer(1)]],   // [3]
    device const float* baseBuffer [[buffer(2)]],    // [(2 + mult) * mult]
    device float* preBuffer [[buffer(3)]],           // [slots][mult]
    device float* postBuffer [[buffer(4)]],          // [slots][mult]
    device float* combBuffer [[buffer(5)]],          // [slots][mult * mult]
    constant uint32_t& mult [[buffer(6)]],
    constant uint32_t& iterations [[buffer(7)]],
    constant float& epsilon [[buffer(8)]],
    constant uint32_t& slotCount [[buffer(9)]],
    uint slot [[thread_position_in_grid]]
) {
    if (slot >= slotCount) return;
    uint n = mult;
    if (n == 0 || n > 16) return;
    uint mixCount = (2 + n) * n;
    device const float* slotLogits = logits + (uint64_t)slot * mixCount;
    device float* pre = preBuffer + (uint64_t)slot * n;
    device float* post = postBuffer + (uint64_t)slot * n;
    device float* comb = combBuffer + (uint64_t)slot * n * n;

    for (uint copy = 0; copy < n; ++copy) {
        float preValue = slotLogits[copy] * scaleBuffer[0] + baseBuffer[copy];
        pre[copy] = 1.0f / (1.0f + exp(-preValue)) + epsilon;
        float postValue = slotLogits[n + copy] * scaleBuffer[1] + baseBuffer[n + copy];
        post[copy] = 2.0f * (1.0f / (1.0f + exp(-postValue)));
    }
    uint base = 2 * n;
    if (n == 4) {
        float m[16];
        // The seed is written in TWO statements on purpose. `a * b + c` in one
        // expression may be contracted to an FMA, and a fused product is one rounding
        // where the general helper's store to `comb` is two — which moves the
        // coefficients by an ulp before the schedule even starts.
        for (uint i = 0; i < 16; ++i) {
            float scaled = slotLogits[base + i] * scaleBuffer[2];
            m[i] = scaled + baseBuffer[base + i];
        }
        dsv41_hc_sinkhorn4(m, iterations, epsilon);
        for (uint i = 0; i < 16; ++i) comb[i] = m[i];
        return;
    }
    for (uint i = 0; i < n * n; ++i) {
        comb[i] = slotLogits[base + i] * scaleBuffer[2] + baseBuffer[base + i];
    }
    dsv41_hc_sinkhorn_into(comb, n, iterations, epsilon);
}

/// MSL Kernel: `hc_pre` — collapse the copies into the one vector a sub-layer
/// reads, optionally snapshotting the stack first.
///
/// The snapshot is why this kernel exists rather than a separate copy: `hc_post`
/// needs the block input that the collapse consumed, and taking it here is one
/// pass instead of two. `snapshot` gates the write rather than a null buffer:
/// an unbound buffer slot is undefined in Metal, not null, so the caller binds
/// `residualOut` on every call and asks for the copy it actually reads back.
/// Grid: (width, 1, 1).
kernel void dsv41_hc_pre_f32(
    device const float* streamBuffer [[buffer(0)]],   // [mult][width]
    device const float* mixBuffer [[buffer(1)]],      // [mult]
    device float* outputBuffer [[buffer(2)]],         // [width]
    device float* residualOut [[buffer(3)]],          // [mult][width], written when snapshot
    constant uint32_t& width [[buffer(4)]],
    constant uint32_t& mult [[buffer(5)]],
    constant uint32_t& snapshot [[buffer(6)]],
    uint dim [[thread_position_in_grid]]
) {
    if (dim >= width) return;
    float accumulator = 0.0f;
    for (uint32_t copy = 0; copy < mult; ++copy) {
        float value = streamBuffer[(uint64_t)copy * width + dim];
        accumulator += mixBuffer[copy] * value;
        if (snapshot != 0) residualOut[(uint64_t)copy * width + dim] = value;
    }
    outputBuffer[dim] = accumulator;
}

/// MSL Kernel: `hc_post` — expand a sub-layer's output back to every copy and mix
/// the block's input in through `comb`.
///
/// `residual` must not alias `streams`: every thread reads all copies of its
/// dimension, so writing them in place would race with the reads of the copies a
/// neighbouring thread is about to use. `dsv41_hc_pre_f32` is what fills the
/// separate buffer.
/// Grid: (width, mult, 1).
kernel void dsv41_hc_post_f32(
    device const float* outputBuffer [[buffer(0)]],   // [width]
    device const float* residualBuffer [[buffer(1)]], // [mult][width]
    device const float* gainsBuffer [[buffer(2)]],    // [mult]
    device const float* combBuffer [[buffer(3)]],     // [mult][mult]
    device float* streamBuffer [[buffer(4)]],         // [mult][width]
    constant uint32_t& width [[buffer(5)]],
    constant uint32_t& mult [[buffer(6)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint dim = pos.x;
    uint copy = pos.y;
    if (dim >= width || copy >= mult) return;
    float total = gainsBuffer[copy] * outputBuffer[dim];
    // The mixing matrix is indexed source-first (`Block.hc_post` sums
    // `comb.unsqueeze(-1) * residual.unsqueeze(-2)` over its middle axis), so an
    // output copy reads a COLUMN of it.
    for (uint32_t source = 0; source < mult; ++source) {
        total += combBuffer[source * mult + copy] * residualBuffer[(uint64_t)source * width + dim];
    }
    streamBuffer[(uint64_t)copy * width + dim] = total;
}

/// MSL Kernel: the mix a forward pass starts from — copy 0 only
/// (`make_identity_pre_mix`). One thread.
kernel void dsv41_hc_identity_mix_f32(
    device float* mixBuffer [[buffer(0)]],
    constant uint32_t& mult [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= mult) return;
    mixBuffer[tid] = (tid == 0) ? 1.0f : 0.0f;
}

// ============================================================================
// MARK: - DeepSeek V4.1 forward-path kernels
//
// The latent cache is the center of this graph: one record per position that is
// both the key and the value for every head, written once and then attended over
// as a GATHERED dense block (window rows first, then the compressed rows the
// indexer selected). Gathering first is what keeps one attention kernel serving
// both halves of CSA2 instead of two kernels with different row addressing.
//
// The cache is resident at FP16 here (`dsv41_store_latent_f16`), and the gathered
// block is a copy of it (`dsv41_gather_latents_f16`), so the attention reads FP16
// records (`dsv41_attention_csa2_f16`). The checkpoint's designed form is E4M3 with
// a per-32 E8M0 footer; that path lands once its quantize/dequantize pair is
// checked against the reference, and until then the load log says which one is in
// use rather than pretending they are equivalent.
// ============================================================================

/// MSL Kernel: rotary embedding over a batch of vectors, with the inverse
/// frequencies computed on the host so the YaRN ramp lives in one place
/// (`DeepSeekV41RoPE.inverseFrequencies`).
///
/// Values pair ADJACENTLY (`row[2i]` with `row[2i+1]`), the layout the checkpoint's
/// `apply_rotary_emb` produces with `view_as_complex`, not the two halves of the
/// slice: the two conventions give different scores for the same weights.
kernel void dsv41_rope_latent(
    device float* vectorBuffer [[buffer(0)]],
    device const float* invFreqBuffer [[buffer(1)]],
    constant uint32_t& rowWidth [[buffer(2)]],
    constant uint32_t& headDim [[buffer(3)]],
    constant uint32_t& pairCount [[buffer(4)]],
    constant uint32_t& basePosition [[buffer(5)]],
    constant uint32_t& batchSize [[buffer(6)]],
    constant uint32_t& sliceOffset [[buffer(7)]],
    constant uint32_t& inverse [[buffer(8)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint pair = pos.x;
    uint tokenIdx = pos.y;
    if (tokenIdx >= batchSize || pair >= pairCount) return;

    // `headDim` of 0 means the whole row is one head (a latent record); otherwise
    // every head of width `headDim` is rotated independently (the query, or one head
    // of the attention output). `sliceOffset` + `2 * pairCount` is the rotated slice
    // inside each head: the decoupled rope payload is the TRAILING `qk_rope_head_dim`
    // values, so the non-rope prefix must not move.
    uint32_t localHeadDim = (headDim == 0u) ? rowWidth : headDim;
    if (sliceOffset + 2u * pairCount > localHeadDim) return;

    float angle = (float)(basePosition + tokenIdx) * invFreqBuffer[pair];
    float cosValue = cos(angle);
    // A conjugated rotation is the same angle with the opposite sign, which is how the
    // attention output's payload is returned to the unrotated frame.
    float sinValue = sin(angle) * (inverse != 0u ? -1.0f : 1.0f);

    uint64_t rowBase = (uint64_t)tokenIdx * (uint64_t)rowWidth;
    for (uint32_t headBase = 0; headBase + localHeadDim <= rowWidth; headBase += localHeadDim) {
        uint64_t lowIndex = rowBase + headBase + sliceOffset + 2u * pair;
        uint64_t highIndex = lowIndex + 1u;
        float low = vectorBuffer[lowIndex];
        float high = vectorBuffer[highIndex];
        vectorBuffer[lowIndex] = low * cosValue - high * sinValue;
        vectorBuffer[highIndex] = low * sinValue + high * cosValue;
    }
}

/// MSL Kernel: writes one position's latent into its cache row as FP16.
/// `physicalRow` is the ring row, resolved on the host.
kernel void dsv41_store_latent_f16(
    device const float* latentBuffer [[buffer(0)]],
    device half* cacheBuffer [[buffer(1)]],
    constant uint64_t& cacheOffset [[buffer(2)]],
    constant uint32_t& width [[buffer(3)]],
    constant uint32_t& physicalRow [[buffer(4)]],
    uint dim [[thread_position_in_grid]]
) {
    if (dim >= width) return;
    uint64_t destination = cacheOffset + ((uint64_t)physicalRow * (uint64_t)width) + dim;
    cacheBuffer[destination] = half(latentBuffer[dim]);
}

/// MSL Kernel: gathers cache rows into a dense block so one attention pass can
/// read window and compressed rows without per-row branching.
/// `rowIndices` holds CACHE rows (already ring-mapped) in attention order.
///
/// Both sides are FP16, so this is a pure copy: the cache is resident at FP16 and
/// the attention reads the block at FP16 (`dsv41_attention_csa2_f16`). It used to
/// widen every record to FP32 on the way out, which the attention then read back,
/// doubling both the block's size and the bytes every head read from it.
kernel void dsv41_gather_latents_f16(
    device const half* cacheBuffer [[buffer(0)]],
    device const uint32_t* rowIndices [[buffer(1)]],
    device half* denseBuffer [[buffer(2)]],
    constant uint64_t& cacheOffset [[buffer(3)]],
    constant uint32_t& width [[buffer(4)]],
    constant uint32_t& rowCount [[buffer(5)]],
    constant uint64_t& destinationRowOffset [[buffer(6)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint dim = pos.x;
    uint row = pos.y;
    if (row >= rowCount || dim >= width) return;
    uint32_t source = rowIndices[row];
    uint64_t destination = (destinationRowOffset + (uint64_t)row) * (uint64_t)width + dim;
    denseBuffer[destination] = cacheBuffer[cacheOffset + ((uint64_t)source * width) + dim];
}

/// MSL Kernel: CSA2 attention for one query position over a dense latent block.
///
/// The sink is an extra logit in the denominator with no value row, so a head can
/// attend to nothing and emit zeros. It is per head and comes from `attn_sink`.
///
/// One THREADGROUP per head, `threads_per_threadgroup` lanes wide, because the
/// shipped shape is the opposite of a wide grid: a compressed layer reads
/// `window + index_topk` rows (128 + 512 on the published checkpoint) of a 512-wide
/// record, and the loop over those rows is serial, so a one-thread-per-head grid is
/// only as wide as the head count and leaves the rest of the die idle while 1.3
/// million multiply-adds run in a single lane. A thread owns whole rows for the dot
/// products and every `laneCount`-th output dimension for the accumulation, and the
/// row scores are kept in threadgroup memory so the three passes share ONE dot
/// product per row instead of recomputing it. The head's maximum and denominator
/// are reductions across the threadgroup, kept in the scratch tail of `scores`.
///
/// `slotPlan` batches several query positions into ONE launch. With a `slotCount`
/// above one the grid is `slotCount * headCount` threadgroups, `slot = groupIdx /
/// headCount` and `head = groupIdx % headCount`, so the slot-major query and output
/// offsets stay `groupIdx * qkHeadDim` and `groupIdx * valueDim`, and the head part
/// of the index is what selects its sink.
/// Slot `s` reads its gathered block at row `s * keyRowStride`, and `slotRowCounts`
/// carries one row count per slot because a block's positions do not all read the
/// same number of rows (the first position of a prompt sees one window row, the
/// eighth sees eight). Leaving `slotPlan` unbound is the single-position form: one
/// dispatch per position, `rowCount` rows, the gathered block at row 0, which is
/// what every caller dispatched before this existed.
struct Dsv41AttentionSlotPlan {
    uint32_t slotCount;
    uint32_t keyRowStride;
};

kernel void dsv41_attention_csa2_f32(
    device const float* queryBuffer [[buffer(0)]],   // [slots * heads * qkHeadDim]
    device const float* keyBuffer [[buffer(1)]],     // [slots * keyRowStride * width]
    device const float* sinkBuffer [[buffer(2)]],    // [heads] or null
    device float* outputBuffer [[buffer(3)]],        // [slots * heads * vHeadDim]
    constant uint32_t& rowCount [[buffer(4)]],
    constant uint32_t& headCount [[buffer(5)]],
    constant uint32_t& qkHeadDim [[buffer(6)]],
    constant uint32_t& valueDim [[buffer(7)]],
    constant uint32_t& width [[buffer(8)]],
    constant Dsv41AttentionSlotPlan* slotPlan [[buffer(9)]],
    device const uint32_t* slotRowCounts [[buffer(10)]],
    threadgroup float* scores [[threadgroup(0)]],    // [max rows + one per SIMD group]
    uint groupIdx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    uint32_t slotCount = (slotPlan != nullptr && slotPlan->slotCount > 1u)
        ? slotPlan->slotCount
        : 1u;
    if (groupIdx >= headCount * slotCount) return;
    uint32_t slot = groupIdx / headCount;
    uint32_t headIdx = groupIdx - slot * headCount;
    uint32_t rows = (slotCount > 1u && slotRowCounts != nullptr)
        ? slotRowCounts[slot]
        : rowCount;
    if (rows == 0u) return;
    uint64_t keyRowBase = (slotCount > 1u)
        ? (uint64_t)slot * (uint64_t)slotPlan->keyRowStride
        : 0u;

    float invSqrt = rsqrt((float)qkHeadDim);
    uint32_t queryBase = groupIdx * qkHeadDim;
    uint32_t queryWidth = min(qkHeadDim, width);
    uint32_t simdCount = (laneCount + 31u) / 32u;
    threadgroup float* partials = scores + rows;

    // The sink is an extra logit with no value row, so it enters the maximum and
    // the denominator and contributes nothing to the output.
    float sinkLogit = (sinkBuffer != nullptr) ? sinkBuffer[headIdx] : -1e30f;

    // Pass 1: one row per thread, the whole dot product in that thread. A row is a
    // contiguous record, so this walks memory forward instead of gathering it.
    float localMax = -1e30f;
    for (uint32_t row = lane; row < rows; row += laneCount) {
        uint64_t keyBase = (keyRowBase + (uint64_t)row) * width;
        float dot = 0.0f;
        for (uint32_t dim = 0; dim < queryWidth; ++dim) {
            dot += queryBuffer[queryBase + dim] * keyBuffer[keyBase + dim];
        }
        float score = dot * invSqrt;
        scores[row] = score;
        localMax = max(localMax, score);
    }
    float warpMax = simd_max(localMax);
    if (laneInSimd == 0) partials[simdIdx] = warpMax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float maxScore = sinkLogit;
    for (uint32_t group = 0; group < simdCount; ++group) {
        maxScore = max(maxScore, partials[group]);
    }

    // Pass 2: the weights replace the scores in place, so the output pass reads
    // them and pays for `exp` once.
    float localSum = 0.0f;
    for (uint32_t row = lane; row < rows; row += laneCount) {
        float weight = exp(scores[row] - maxScore);
        scores[row] = weight;
        localSum += weight;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float warpSum = simd_sum(localSum);
    if (laneInSimd == 0) partials[simdIdx] = warpSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float denominator = (sinkBuffer != nullptr) ? exp(sinkLogit - maxScore) : 0.0f;
    for (uint32_t group = 0; group < simdCount; ++group) {
        denominator += partials[group];
    }
    float inverse = denominator > 0.0f ? (1.0f / denominator) : 0.0f;

    // Pass 3: one thread per output dimension, so this is an accumulator rather
    // than a reduction: threads own disjoint dimensions and never collide.
    uint32_t valueWidth = min(valueDim, width);
    uint32_t outputBase = groupIdx * valueDim;
    for (uint32_t dim = lane; dim < valueWidth; dim += laneCount) {
        float accumulator = 0.0f;
        for (uint32_t row = 0; row < rows; ++row) {
            accumulator += scores[row] * keyBuffer[(keyRowBase + (uint64_t)row) * width + dim];
        }
        outputBuffer[outputBase + dim] = accumulator * inverse;
    }
    // A record narrower than the value head leaves a tail that no row fills.
    for (uint32_t dim = valueWidth + lane; dim < valueDim; dim += laneCount) {
        outputBuffer[outputBase + dim] = 0.0f;
    }
}

/// MSL Kernel: `dsv41_attention_csa2_f32` over an FP16 gathered block, with four
/// independent accumulators.
///
/// Same rule, same addressing, same slot dimension, same threadgroup shape. Two
/// things differ, and the measurement is what separated them:
///
/// 1. The key records arrive as `half`, because the block is a copy of cache rows
///    and the cache is resident at FP16 (`dsv41_store_latent_f16`). Widening each
///    record to FP32 on the way into the block and reading it back doubled the
///    bytes moved for no information at all. `float(key)` is exact, so the values
///    the arithmetic sees are the cache's own.
/// 2. The dot product and the value sum run on four accumulators. `dot += q * k`
///    is a `width`-long dependent chain of FMAs, and that chain, not bandwidth, is
///    what the stage was paying: halving the record left the cost unchanged at
///    every published row count, while breaking the chain into four took the same
///    kernel 2.7x faster (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #17"). The two are
///    not additive in the way they look — once the chain is broken the byte saving
///    is worth about a tenth, because the reads were never the limit.
///
/// The summation ORDER therefore differs from the FP32 kernel, so the two agree to
/// float rounding rather than to the bit. Anything that needs the exact serial
/// order is a numerical question about the reference, not about this kernel; the
/// parity tests pin the rule against `DeepSeekV41CPUForward` at their own bars
/// (`DeepSeekV41DeviceGraphParityTests`).
///
/// The FP32 kernel is kept as the baseline this A/B measured against, and it is
/// what `#5`-`#16` recorded; every timing case now reads the FP16 form above, so
/// even those numbers describe the shipped kernel.
kernel void dsv41_attention_csa2_f16(
    device const float* queryBuffer [[buffer(0)]],   // [slots * heads * qkHeadDim]
    device const half* keyBuffer [[buffer(1)]],      // [slots * keyRowStride * width]
    device const float* sinkBuffer [[buffer(2)]],    // [heads] or null
    device float* outputBuffer [[buffer(3)]],        // [slots * heads * vHeadDim]
    constant uint32_t& rowCount [[buffer(4)]],
    constant uint32_t& headCount [[buffer(5)]],
    constant uint32_t& qkHeadDim [[buffer(6)]],
    constant uint32_t& valueDim [[buffer(7)]],
    constant uint32_t& width [[buffer(8)]],
    constant Dsv41AttentionSlotPlan* slotPlan [[buffer(9)]],
    device const uint32_t* slotRowCounts [[buffer(10)]],
    threadgroup float* scores [[threadgroup(0)]],    // [max rows + one per SIMD group]
    uint groupIdx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    uint32_t slotCount = (slotPlan != nullptr && slotPlan->slotCount > 1u)
        ? slotPlan->slotCount
        : 1u;
    if (groupIdx >= headCount * slotCount) return;
    uint32_t slot = groupIdx / headCount;
    uint32_t headIdx = groupIdx - slot * headCount;
    uint32_t rows = (slotCount > 1u && slotRowCounts != nullptr)
        ? slotRowCounts[slot]
        : rowCount;
    if (rows == 0u) return;
    uint64_t keyRowBase = (slotCount > 1u)
        ? (uint64_t)slot * (uint64_t)slotPlan->keyRowStride
        : 0u;

    float invSqrt = rsqrt((float)qkHeadDim);
    uint32_t queryBase = groupIdx * qkHeadDim;
    uint32_t queryWidth = min(qkHeadDim, width);
    uint32_t simdCount = (laneCount + 31u) / 32u;
    threadgroup float* partials = scores + rows;
    float sinkLogit = (sinkBuffer != nullptr) ? sinkBuffer[headIdx] : -1e30f;

    // Pass 1: one row per thread, the whole dot product in that thread, FOUR
    // independent accumulators. A single `dot +=` is a 512-long dependent chain of
    // FMAs, and the measurement that built this kernel showed the stage is limited
    // by that chain rather than by the bytes it reads: halving the record from FP32
    // to FP16 left the cost unchanged at every published row count
    // (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #17"). Four chains shorten it 4x.
    float localMax = -1e30f;
    for (uint32_t row = lane; row < rows; row += laneCount) {
        uint64_t keyBase = (keyRowBase + (uint64_t)row) * width;
        float dot0 = 0.0f;
        float dot1 = 0.0f;
        float dot2 = 0.0f;
        float dot3 = 0.0f;
        uint32_t dim = 0;
        if (width % 4u == 0u && queryWidth % 4u == 0u) {
            // A row is contiguous and `width` is a multiple of four, so the record
            // can be walked four halves at a time off one 8-byte load.
            device const half4* keyRow = (device const half4*)(keyBuffer + keyBase);
            for (uint32_t group = 0; group < queryWidth / 4u; ++group) {
                half4 record = keyRow[group];
                dot0 += queryBuffer[queryBase + 4u * group] * float(record.x);
                dot1 += queryBuffer[queryBase + 4u * group + 1u] * float(record.y);
                dot2 += queryBuffer[queryBase + 4u * group + 2u] * float(record.z);
                dot3 += queryBuffer[queryBase + 4u * group + 3u] * float(record.w);
            }
        } else {
            for (; dim + 4u <= queryWidth; dim += 4u) {
                dot0 += queryBuffer[queryBase + dim] * float(keyBuffer[keyBase + dim]);
                dot1 += queryBuffer[queryBase + dim + 1u] * float(keyBuffer[keyBase + dim + 1u]);
                dot2 += queryBuffer[queryBase + dim + 2u] * float(keyBuffer[keyBase + dim + 2u]);
                dot3 += queryBuffer[queryBase + dim + 3u] * float(keyBuffer[keyBase + dim + 3u]);
            }
            for (; dim < queryWidth; ++dim) {
                dot0 += queryBuffer[queryBase + dim] * float(keyBuffer[keyBase + dim]);
            }
        }
        float score = ((dot0 + dot1) + (dot2 + dot3)) * invSqrt;
        scores[row] = score;
        localMax = max(localMax, score);
    }
    float warpMax = simd_max(localMax);
    if (laneInSimd == 0) partials[simdIdx] = warpMax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float maxScore = sinkLogit;
    for (uint32_t group = 0; group < simdCount; ++group) {
        maxScore = max(maxScore, partials[group]);
    }

    // Pass 2: the weights replace the scores in place.
    float localSum = 0.0f;
    for (uint32_t row = lane; row < rows; row += laneCount) {
        float weight = exp(scores[row] - maxScore);
        scores[row] = weight;
        localSum += weight;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float warpSum = simd_sum(localSum);
    if (laneInSimd == 0) partials[simdIdx] = warpSum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float denominator = (sinkBuffer != nullptr) ? exp(sinkLogit - maxScore) : 0.0f;
    for (uint32_t group = 0; group < simdCount; ++group) {
        denominator += partials[group];
    }
    float inverse = denominator > 0.0f ? (1.0f / denominator) : 0.0f;

    // Pass 3: one thread per output dimension, four independent accumulators over
    // the rows for the same reason pass 1 has four: the weight-times-value sum is
    // a dependent chain as long as the row count, and consecutive rows are a
    // `width`-wide stride apart, so the four loads are independent.
    uint32_t valueWidth = min(valueDim, width);
    uint32_t outputBase = groupIdx * valueDim;
    for (uint32_t dim = lane; dim < valueWidth; dim += laneCount) {
        float part0 = 0.0f;
        float part1 = 0.0f;
        float part2 = 0.0f;
        float part3 = 0.0f;
        uint32_t row = 0;
        for (; row + 4u <= rows; row += 4u) {
            part0 += scores[row] * float(keyBuffer[(keyRowBase + (uint64_t)row) * width + dim]);
            part1 += scores[row + 1u]
                * float(keyBuffer[(keyRowBase + (uint64_t)(row + 1u)) * width + dim]);
            part2 += scores[row + 2u]
                * float(keyBuffer[(keyRowBase + (uint64_t)(row + 2u)) * width + dim]);
            part3 += scores[row + 3u]
                * float(keyBuffer[(keyRowBase + (uint64_t)(row + 3u)) * width + dim]);
        }
        for (; row < rows; ++row) {
            part0 += scores[row] * float(keyBuffer[(keyRowBase + (uint64_t)row) * width + dim]);
        }
        outputBuffer[outputBase + dim] =
            ((part0 + part1) + (part2 + part3)) * inverse;
    }
    for (uint32_t dim = valueWidth + lane; dim < valueDim; dim += laneCount) {
        outputBuffer[outputBase + dim] = 0.0f;
    }
}

/// MSL Kernel: pools `ratio` projected rows into one compressed row, weighted by
/// the per-dimension softmax of the compressor's gate logits.
/// One threadgroup per output dimension; the block size is `ratio`, never more
/// than a handful, so a serial reduction per dimension is the cheap form.
kernel void dsv41_pool_latents_f32(
    device const float* latentBuffer [[buffer(0)]],  // [ratio * width]
    device const float* gateBuffer [[buffer(1)]],    // [ratio * width]
    device float* pooledBuffer [[buffer(2)]],        // [width]
    constant uint32_t& width [[buffer(3)]],
    constant uint32_t& blockSize [[buffer(4)]],
    uint dim [[thread_position_in_grid]]
) {
    if (dim >= width || blockSize == 0) return;

    // The gate is per DIMENSION: `score.softmax(dim=2)` runs over the group axis
    // of a [batch, groups, ratio, head_dim] tensor, so this channel's weights are
    // its own softmax over the group, not one shared weight per row.
    float maxGate = -1e30f;
    for (uint32_t row = 0; row < blockSize; ++row) {
        maxGate = max(maxGate, gateBuffer[(uint64_t)row * width + dim]);
    }
    float total = 0.0f;
    for (uint32_t row = 0; row < blockSize; ++row) {
        total += exp(gateBuffer[(uint64_t)row * width + dim] - maxGate);
    }
    float inverse = total > 0.0f ? (1.0f / total) : (1.0f / (float)blockSize);

    float accumulator = 0.0f;
    for (uint32_t row = 0; row < blockSize; ++row) {
        float weight = total > 0.0f
            ? exp(gateBuffer[(uint64_t)row * width + dim] - maxGate) * inverse
            : inverse;
        accumulator += weight * latentBuffer[(uint64_t)row * width + dim];
    }
    pooledBuffer[dim] = accumulator;
}

/// MSL Kernel: the indexer's score for every compressed row, one thread per row.
///
/// The rule is `Indexer.forward`, and none of its three parts is a rescaling of
/// another: each head's dot is RECTIFIED before it is weighted, the heads are
/// SUMMED rather than maxed, and `index_head_dim ** -0.5 * index_n_heads ** -0.5`
/// is folded into `headWeights` so a row several heads like beats a row one head
/// loves. A row past the query's frontier scores -inf: a compressed row only
/// becomes visible once the query has passed its last token.
///
/// The four accumulators are not decoration. A 512-long dependent FMA chain in one
/// lane cost the attention kernel 2.7x until it was split (`DSV4.1 #17`).
kernel void dsv41_indexer_scores_f32(
    device const float* queryBuffer [[buffer(0)]],   // [headCount * headWidth]
    device const float* keyBuffer [[buffer(1)]],     // [rowCount * headWidth]
    device const float* weightsBuffer [[buffer(2)]], // [headCount]
    device float* scores [[buffer(3)]],              // [rowCount]
    constant uint32_t& headCount [[buffer(4)]],
    constant uint32_t& headWidth [[buffer(5)]],
    constant uint32_t& rowCount [[buffer(6)]],
    constant uint32_t& visibleRows [[buffer(7)]],
    constant float& weightScale [[buffer(8)]],
    uint row [[thread_position_in_grid]]
) {
    if (row >= rowCount) return;
    if (row >= visibleRows) {
        scores[row] = -INFINITY;
        return;
    }
    uint64_t keyBase = (uint64_t)row * headWidth;
    float total = 0.0f;
    for (uint32_t head = 0; head < headCount; ++head) {
        uint32_t queryBase = head * headWidth;
        float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
        uint32_t dim = 0;
        for (; dim + 3 < headWidth; dim += 4) {
            a += queryBuffer[queryBase + dim] * keyBuffer[keyBase + dim];
            b += queryBuffer[queryBase + dim + 1] * keyBuffer[keyBase + dim + 1];
            c += queryBuffer[queryBase + dim + 2] * keyBuffer[keyBase + dim + 2];
            d += queryBuffer[queryBase + dim + 3] * keyBuffer[keyBase + dim + 3];
        }
        for (; dim < headWidth; ++dim) {
            a += queryBuffer[queryBase + dim] * keyBuffer[keyBase + dim];
        }
        float dot = (a + b) + (c + d);
        if (dot > 0.0f) total += dot * weightsBuffer[head] * weightScale;
    }
    scores[row] = total;
}

/// MSL Kernel: scored top-k routing with a per-expert selection bias.
///
/// The rule is `Gate.forward`: `score = fn(logit / gate_temp)`, selection ranks by
/// `score + bias`, and the mixture weight of a selected expert is its own unbiased
/// `score`. The bias therefore changes WHICH experts run but never how much weight
/// they get.
///
/// `scoringFunction` is 0 = sigmoid, 1 = sqrtsoftplus. Softmax (2) is a
/// distribution over all experts and needs a second pass over them, so the
/// executor refuses it rather than computing it one expert at a time.
/// Grid: (slots, 1, 1) — one thread per position.
///
/// The scan and its insertion sort are serial over the experts, which is one
/// thread's worth of work, so a block runs its positions as concurrent threads in
/// one dispatch instead of one dispatch per position. `slots` is 1 for a decode
/// step. `indexStride` is the readback buffer's per-slot stride in UINT32s (the
/// caller pads it to at least four entries per slot, so it is not `topK`).
kernel void dsv41_router_topk(
    device const float* logits [[buffer(0)]],
    device const float* biasBuffer [[buffer(1)]],     // may be null
    device uint32_t* expertIndices [[buffer(2)]],
    device float* expertWeights [[buffer(3)]],
    constant uint32_t& expertCount [[buffer(4)]],
    constant uint32_t& topK [[buffer(5)]],
    constant float& scalingFactor [[buffer(6)]],
    constant uint32_t& normalise [[buffer(7)]],
    constant uint32_t& scoringFunction [[buffer(8)]],
    constant float& gateTemp [[buffer(9)]],
    constant uint32_t& indexStride [[buffer(10)]],
    constant uint32_t& slotCount [[buffer(11)]],
    uint slot [[thread_position_in_grid]]
) {
    if (slot >= slotCount || expertCount == 0 || topK == 0) return;
    device const float* slotLogits = logits + (uint64_t)slot * expertCount;
    device uint32_t* slotIndices = expertIndices + (uint64_t)slot * indexStride;
    device float* slotWeights = expertWeights + (uint64_t)slot * topK;
    uint32_t count = min(topK, expertCount);
    // Leaving here would keep the previous token's routing in the readback buffer,
    // so an impossible top-k fails by being visibly wrong rather than silently
    // stale. The published checkpoint's top-k is ~6.
    if (count > 64u || expertCount > 65536u) {
        for (uint32_t rank = 0; rank < count && rank < 64u; ++rank) {
            slotIndices[rank] = 0u;
            slotWeights[rank] = 0.0f;
        }
        return;
    }

    // Selection is a bounded insertion sort: scan the experts once, keeping the
    // best `count` in descending order, ties broken by ascending expert id so the
    // selection is deterministic and a reused prefix routes identically.
    float topScore[64];
    float topWeight[64];
    uint32_t topIndex[64];
    uint32_t filled = 0;

    float temperature = gateTemp > 0.0f ? gateTemp : 1.0f;
    for (uint32_t expert = 0; expert < expertCount; ++expert) {
        float logit = slotLogits[expert] / temperature;
        // The weight is the UNBIASED score; the bias only moves the ranking.
        float weight = (scoringFunction == 0u)
            ? (logit >= 0.0f ? (1.0f / (1.0f + exp(-logit)))
                             : (exp(logit) / (1.0f + exp(logit))))
            : sqrt(max(logit, 0.0f) + log(1.0f + exp(-fabs(logit))));
        float score = weight + ((biasBuffer != nullptr) ? biasBuffer[expert] : 0.0f);

        uint32_t position = filled;
        while (position > 0) {
            bool goesBefore = score > topScore[position - 1]
                || (score == topScore[position - 1] && expert < topIndex[position - 1]);
            if (!goesBefore) break;
            position--;
        }
        if (filled < count) {
            for (uint32_t move = filled; move > position; --move) {
                topScore[move] = topScore[move - 1];
                topWeight[move] = topWeight[move - 1];
                topIndex[move] = topIndex[move - 1];
            }
            topScore[position] = score;
            topWeight[position] = weight;
            topIndex[position] = expert;
            filled++;
        } else if (position < count) {
            for (uint32_t move = count - 1; move > position; --move) {
                topScore[move] = topScore[move - 1];
                topWeight[move] = topWeight[move - 1];
                topIndex[move] = topIndex[move - 1];
            }
            topScore[position] = score;
            topWeight[position] = weight;
            topIndex[position] = expert;
        }
    }

    // `norm_topk_prob and topk > 1`, with the training-time 1e-20 rather than
    // `norm_eps` (`Gate.forward`).
    float total = 0.0f;
    if (normalise != 0u && filled > 1u) {
        for (uint32_t rank = 0; rank < filled; ++rank) total += topWeight[rank];
        total += 1e-20f;
    }
    for (uint32_t rank = 0; rank < filled; ++rank) {
        float mixWeight = topWeight[rank];
        if (normalise != 0u && total > 0.0f) mixWeight /= total;
        if (scalingFactor > 0.0f) mixWeight *= scalingFactor;
        slotIndices[rank] = topIndex[rank];
        slotWeights[rank] = mixWeight;
    }
}

/// MSL Kernel: the router's scored top-k with one SIMD group per position, which
/// is the form a decode step ships.
///
/// Same buffers, same rule and the same arithmetic as `dsv41_router_topk`; what
/// changes is who does the work. That kernel scans all `expertCount` experts on
/// ONE thread, and `#63` measured it at 72 us per position for 384 experts —
/// 6.6% of a decode's device time — because each expert costs three
/// transcendentals (`sqrtsoftplus`) and the top-`k` arrays are declared at their
/// bound (64) and indexed dynamically, so they live in local memory.
///
/// Here lane `l` scans experts `l, l + lanes, ...` (a coalesced read), keeps its
/// own `count` best in fixed-size registers, and publishes them to threadgroup
/// memory; lane 0 then merges `lanes x count` sorted candidates with the SAME
/// total order the one-thread scan uses (score descending, expert id ascending),
/// so the result is the one-thread kernel's, exactly — the score of an expert does
/// not depend on who computed it and no sum is re-associated.
///
/// `count` is bounded by 8 here (the published top-k is 6): the plan sends a
/// wider top-k back to the one-thread form rather than spilling the merge.
/// Grid: (slots, 1, 1) threadgroups of `lanes` threads.
kernel void dsv41_router_topk_lanes(
    device const float* logits [[buffer(0)]],
    device const float* biasBuffer [[buffer(1)]],     // may be null
    device uint32_t* expertIndices [[buffer(2)]],
    device float* expertWeights [[buffer(3)]],
    constant uint32_t& expertCount [[buffer(4)]],
    constant uint32_t& topK [[buffer(5)]],
    constant float& scalingFactor [[buffer(6)]],
    constant uint32_t& normalise [[buffer(7)]],
    constant uint32_t& scoringFunction [[buffer(8)]],
    constant float& gateTemp [[buffer(9)]],
    constant uint32_t& indexStride [[buffer(10)]],
    constant uint32_t& slotCount [[buffer(11)]],
    threadgroup float* candidateScores [[threadgroup(0)]],    // [lanes][8]
    threadgroup float* candidateWeights [[threadgroup(1)]],   // [lanes][8]
    threadgroup uint32_t* candidateIndices [[threadgroup(2)]],// [lanes][8]
    uint slot [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint lanes [[threads_per_threadgroup]]
) {
    if (slot >= slotCount || expertCount == 0 || topK == 0 || lanes == 0) return;
    uint32_t count = min(min(topK, expertCount), 8u);
    device const float* slotLogits = logits + (uint64_t)slot * expertCount;
    device uint32_t* slotIndices = expertIndices + (uint64_t)slot * indexStride;
    device float* slotWeights = expertWeights + (uint64_t)slot * topK;

    float topScore[8];
    float topWeight[8];
    uint32_t topIndex[8];
    uint32_t filled = 0;

    float temperature = gateTemp > 0.0f ? gateTemp : 1.0f;
    for (uint32_t expert = lane; expert < expertCount; expert += lanes) {
        float logit = slotLogits[expert] / temperature;
        // The weight is the UNBIASED score; the bias only moves the ranking.
        float weight = (scoringFunction == 0u)
            ? (logit >= 0.0f ? (1.0f / (1.0f + exp(-logit)))
                             : (exp(logit) / (1.0f + exp(logit))))
            : sqrt(max(logit, 0.0f) + log(1.0f + exp(-fabs(logit))));
        float score = weight + ((biasBuffer != nullptr) ? biasBuffer[expert] : 0.0f);

        uint32_t position = filled;
        while (position > 0) {
            bool goesBefore = score > topScore[position - 1]
                || (score == topScore[position - 1] && expert < topIndex[position - 1]);
            if (!goesBefore) break;
            position--;
        }
        if (filled < count) {
            for (uint32_t move = filled; move > position; --move) {
                topScore[move] = topScore[move - 1];
                topWeight[move] = topWeight[move - 1];
                topIndex[move] = topIndex[move - 1];
            }
            topScore[position] = score;
            topWeight[position] = weight;
            topIndex[position] = expert;
            filled++;
        } else if (position < count) {
            for (uint32_t move = count - 1; move > position; --move) {
                topScore[move] = topScore[move - 1];
                topWeight[move] = topWeight[move - 1];
                topIndex[move] = topIndex[move - 1];
            }
            topScore[position] = score;
            topWeight[position] = weight;
            topIndex[position] = expert;
        }
    }

    // An unfilled rank is -infinity, which no real score can be, so a sentinel can
    // never win the merge's `simd_max` while any real candidate remains — no second
    // count array is needed.
    //
    // A score that is not FINITE is folded to that same -infinity. A NaN would
    // otherwise make `simd_max` undefined and make `score == bestScore` false on
    // every lane, so the merge would take `0xFFFFFFFF` as an expert INDEX and the
    // caller would read an out-of-range bank.
    uint32_t base = lane * 8u;
    for (uint32_t rank = 0; rank < 8u; ++rank) {
        bool held = rank < filled;
        float score = held ? topScore[rank] : -INFINITY;
        if (!isfinite(score)) score = -INFINITY;
        candidateScores[base + rank] = score;
        candidateWeights[base + rank] = held ? topWeight[rank] : 0.0f;
        candidateIndices[base + rank] = held ? topIndex[rank] : 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The merge is the k-way one, and it runs on every lane: each round takes the
    // best remaining head across the lanes with `simd_max`, then the winning
    // expert's id with `simd_min` — so ties resolve to the LOWER expert id exactly
    // as the one-thread scan's insertion does, without needing the lower lane to
    // win. A serial merge over `lanes x count` candidates was implemented first and
    // cost 48 us: its lists are dynamically indexed thread arrays, i.e. local
    // memory, and that is the same defect this kernel exists to remove.
    uint32_t head = 0;
    float total = 0.0f;
    // Every lane runs every round: the shuffles need uniform control flow, so the
    // writes are conditioned on `lane == 0` rather than branched out of.
    for (uint32_t rank = 0; rank < count; ++rank) {
        // `head` advances at most once per round, so it is below `count` on entry.
        float score = candidateScores[base + head];
        uint32_t expert = candidateIndices[base + head];
        float weight = candidateWeights[base + head];

        float bestScore = simd_max(score);
        uint32_t bestExpert = simd_min(score == bestScore ? expert : 0xFFFFFFFFu);
        // Every remaining candidate was unusable (no finite score at all), so the
        // sentinel is all `simd_min` could return. It must not reach the caller as
        // an expert index: expert 0 is in range and deterministic, and the weights
        // stay 0 below, so the mixture contributes nothing rather than reading a
        // bank that does not exist.
        if (bestExpert == 0xFFFFFFFFu) bestExpert = 0u;
        bool won = score == bestScore && expert == bestExpert;
        float wonWeight = simd_sum(won ? weight : 0.0f);
        if (won) head++;
        if (lane == 0) {
            total += wonWeight;
            slotIndices[rank] = bestExpert;
            // The selection is staged in the OUTPUT buffer: lane 0's own candidate
            // table is still being read by later rounds (`base + head`), so writing
            // the chosen weight back into it would clobber a candidate.
            slotWeights[rank] = wonWeight;
        }
    }
    if (lane != 0) return;

    // `norm_topk_prob and topk > 1`, with the training-time 1e-20 rather than
    // `norm_eps` (`Gate.forward`).
    if (normalise != 0u && count > 1u) total += 1e-20f;
    for (uint32_t rank = 0; rank < count; ++rank) {
        float mixWeight = slotWeights[rank];
        if (normalise != 0u && total > 0.0f) mixWeight /= total;
        if (scalingFactor > 0.0f) mixWeight *= scalingFactor;
        slotWeights[rank] = mixWeight;
    }
}

// ============================================================================
// MARK: - DeepSeek V4.1 executor kernels
//
// Three gaps the first kernel pass left, all found by writing the device
// executor against the stage list:
//
//   * the dense linears are E4M3 with ue8m0 scales on a 32x32 grid, and the only
//     fused SwiGLU / weighted-down kernels in the repo are the V3 128x128 grid
//     (bf16 row scales) and the MXFP4 pair. Neither can be reuse-pointed at a
//     32x32 ue8m0 tensor, so the two FFN shapes are here rather than perturbing
//     a kernel every other family's decode depends on,
//   * the norms read their gain through a shard byte offset that assumes bf16.
//     The checkpoints that carry fp8 linears also carry bf16 norms, but a
//     converted checkpoint may not, and a norm gain read at the wrong stride is
//     a silently-wrong result rather than a crash. The executor therefore
//     resolves every gain to a plain FP32 vector once, at load, and the kernel
//     below reads that.
// ============================================================================

/// MSL Kernel: RMSNorm over a doubled-precision FP32 gain vector.
///
/// One threadgroup per row, in-place safe (each lane only touches the indices it
/// reads, and the reduction before the write pass is a barrier). `gainBuffer`
/// always has `dim` entries: the executor substitutes ones when the checkpoint
/// publishes no gain for the slot, which is what the reference's rmsNorm does
/// when the gain's width disagrees with the input.
kernel void dsv41_rmsnorm_f32_gain(
    device const float* inVector [[buffer(0)]],
    device const float* gainBuffer [[buffer(1)]],
    device float* outVector [[buffer(2)]],
    constant uint32_t& dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    threadgroup float* sharedWarpSums [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint tgIdx [[threadgroup_position_in_grid]]
) {
    if (dim == 0) return;
    device const float* inPtr = inVector + (uint64_t)tgIdx * (uint64_t)dim;
    device float* outPtr = outVector + (uint64_t)tgIdx * (uint64_t)dim;

    float localSum = 0.0f;
    for (uint32_t i = tid; i < dim; i += tgSize) {
        float value = inPtr[i];
        localSum += value * value;
    }
    float totalSum = threadgroup_reduce_sum(localSum, sharedWarpSums, tid, tgSize);
    float invRms = rsqrt(totalSum / (float)dim + eps);

    for (uint32_t i = tid; i < dim; i += tgSize) {
        outPtr[i] = inPtr[i] * invRms * gainBuffer[i];
    }
}

/// MSL Kernel: fused E4M3 32x32 block-scaled SwiGLU gate+up with the
/// checkpoint's `swiglu_limit`. Numerically the same rule as
/// `dsv41_mxfp4_swiglu_gate_up`: write `silu(min(gate, limit)) *
/// clamp(up, -limit, limit)`, and let a non-positive limit disable the clamp.
kernel void dsv41_fp8_block32_swiglu_gate_up(
    device const uchar* gateWeightBuffer [[buffer(0)]],
    device const uchar* gateScaleBuffer [[buffer(1)]],
    device const uchar* upWeightBuffer [[buffer(2)]],
    device const uchar* upScaleBuffer [[buffer(3)]],
    device const float* inputVector [[buffer(4)]],
    device float* outputVector [[buffer(5)]],
    constant uint64_t& gateWeightOffset [[buffer(6)]],
    constant uint64_t& gateScaleOffset [[buffer(7)]],
    constant uint64_t& upWeightOffset [[buffer(8)]],
    constant uint64_t& upScaleOffset [[buffer(9)]],
    constant uint32_t& inDim [[buffer(10)]],
    constant uint32_t& outDim [[buffer(11)]],
    constant float& swigluLimit [[buffer(12)]],
    uint2 pos [[thread_position_in_grid]]
) {
    uint row = pos.x;
    uint tokenIdx = pos.y;
    if (row >= outDim || (inDim % 32u) != 0u) return;

    const uint32_t blockCount = inDim / 32u;
    const uint32_t scaleRowBase = (row / 32u) * blockCount;
    uint64_t rowByte = (uint64_t)row * (uint64_t)inDim;
    uint64_t rowScale = scaleRowBase;

    device const uchar* gPtr = gateWeightBuffer + gateWeightOffset + rowByte;
    device const uchar* gsPtr = gateScaleBuffer + gateScaleOffset + rowScale;
    device const uchar* uPtr = upWeightBuffer + upWeightOffset + rowByte;
    device const uchar* usPtr = upScaleBuffer + upScaleOffset + rowScale;
    device const float* xPtr = inputVector + ((uint64_t)tokenIdx * (uint64_t)inDim);

    float gate = 0.0f;
    float up = 0.0f;
    for (uint32_t block = 0; block < blockCount; ++block) {
        float gScale = decode_e8m0_scale(gsPtr[block]);
        float uScale = decode_e8m0_scale(usPtr[block]);
        uint32_t base = block * 32u;
        float gateDot = 0.0f;
        float upDot = 0.0f;
        for (uint32_t i = 0; i < 8; ++i) {
            uint32_t at = base + i * 4u;
            uchar4 g4 = *(device const uchar4*)(gPtr + at);
            uchar4 u4 = *(device const uchar4*)(uPtr + at);
            float4 x4 = *(device const float4*)(xPtr + at);
            gateDot += unpack_e4m3(g4.x) * x4.x;
            gateDot += unpack_e4m3(g4.y) * x4.y;
            gateDot += unpack_e4m3(g4.z) * x4.z;
            gateDot += unpack_e4m3(g4.w) * x4.w;
            upDot += unpack_e4m3(u4.x) * x4.x;
            upDot += unpack_e4m3(u4.y) * x4.y;
            upDot += unpack_e4m3(u4.z) * x4.z;
            upDot += unpack_e4m3(u4.w) * x4.w;
        }
        gate += gateDot * gScale;
        up += upDot * uScale;
    }
    if (swigluLimit > 0.0f) {
        gate = min(gate, swigluLimit);
        up = clamp(up, -swigluLimit, swigluLimit);
    }
    float siluGate = gate / (1.0f + exp(-gate));
    outputVector[((uint64_t)tokenIdx * (uint64_t)outDim) + row] = siluGate * up;
}

/// MSL Kernel: weighted E4M3 32x32 block-scaled down-projection accumulate.
/// One dispatch per expert so the top-k mixture folds into one vector without a
/// host round trip per expert, exactly like `dsv41_mxfp4_down_accumulate`.
kernel void dsv41_fp8_block32_down_accumulate(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const float* activationVector [[buffer(2)]],
    device float* outputVector [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    constant float& routingWeight [[buffer(8)]],
    uint row [[thread_position_in_grid]]
) {
    if (row >= outDim || (inDim % 32u) != 0u) return;

    const uint32_t blockCount = inDim / 32u;
    const uint32_t scaleRowBase = (row / 32u) * blockCount;
    device const uchar* wPtr = rawWeightBuffer + weightOffset + ((uint64_t)row * (uint64_t)inDim);
    device const uchar* sPtr = rawScaleBuffer + scaleOffset + scaleRowBase;

    float total = 0.0f;
    for (uint32_t block = 0; block < blockCount; ++block) {
        float blockScale = decode_e8m0_scale(sPtr[block]);
        uint32_t base = block * 32u;
        float blockDot = 0.0f;
        for (uint32_t i = 0; i < 8; ++i) {
            uint32_t at = base + i * 4u;
            uchar4 w4 = *(device const uchar4*)(wPtr + at);
            float4 x4 = *(device const float4*)(activationVector + at);
            blockDot += unpack_e4m3(w4.x) * x4.x;
            blockDot += unpack_e4m3(w4.y) * x4.y;
            blockDot += unpack_e4m3(w4.z) * x4.z;
            blockDot += unpack_e4m3(w4.w) * x4.w;
        }
        total += blockDot * blockScale;
    }
    outputVector[row] += routingWeight * total;
}

/// MSL Kernel: fused E4M3 32x32 block-scaled gate+up, one threadgroup per row.
///
/// `dsv41_fp8_block32_swiglu_gate_up` gives a thread a whole output row, so a warp's
/// 32 lanes walk 32 rows that are a full row width apart and every lane's eight
/// UInt8 loads pull their own sector. That is the shape `#20` replaced for the plain
/// GEMV and for the MXFP4 mixture, and the FP8 shared expert -- the largest single
/// stage of a decode -- kept it, which is why it read at 109-113 GB/s where the
/// routed experts read at 352 (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #60").
///
/// Here a threadgroup owns one output row: lane `l` covers blocks `l, l + lanes, ...`,
/// so a warp's 32 lanes read one contiguous 1 KB window per step. The checkpoint's
/// scale grid is 32x32, so 32 consecutive rows share a scale row and each lane reads
/// its byte per block exactly as the one-thread form does.
///
/// Grid: (outDim * batchSize, 1, 1) flat, `row = groupIdx % outDim` and the token is
/// `groupIdx / outDim`, the shape `dsv41_fp8_block32_gemv_rows` uses.
/// `[[threadgroup(0)]]` needs two floats per 32 lanes (one for gate, one for up).
kernel void dsv41_fp8_block32_swiglu_gate_up_rows(
    device const uchar* gateWeightBuffer [[buffer(0)]],
    device const uchar* gateScaleBuffer [[buffer(1)]],
    device const uchar* upWeightBuffer [[buffer(2)]],
    device const uchar* upScaleBuffer [[buffer(3)]],
    device const float* inputVector [[buffer(4)]],
    device float* outputVector [[buffer(5)]],
    constant uint64_t& gateWeightOffset [[buffer(6)]],
    constant uint64_t& gateScaleOffset [[buffer(7)]],
    constant uint64_t& upWeightOffset [[buffer(8)]],
    constant uint64_t& upScaleOffset [[buffer(9)]],
    constant uint32_t& inDim [[buffer(10)]],
    constant uint32_t& outDim [[buffer(11)]],
    constant float& swigluLimit [[buffer(12)]],
    threadgroup float* partials [[threadgroup(0)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (inDim == 0u || outDim == 0u || (inDim % 32u) != 0u) return;

    uint32_t row = groupIdx % outDim;
    uint32_t tokenIdx = groupIdx / outDim;
    uint32_t blockCount = inDim / 32u;
    uint32_t scaleRowBase = (row / 32u) * blockCount;
    uint64_t rowByte = (uint64_t)row * (uint64_t)inDim;

    device const uchar* gRow = gateWeightBuffer + gateWeightOffset + rowByte;
    device const uchar* gsRow = gateScaleBuffer + gateScaleOffset + scaleRowBase;
    device const uchar* uRow = upWeightBuffer + upWeightOffset + rowByte;
    device const uchar* usRow = upScaleBuffer + upScaleOffset + scaleRowBase;
    device const float* xRow = inputVector + ((uint64_t)tokenIdx * (uint64_t)inDim);

    float gate0 = 0.0f;
    float gate1 = 0.0f;
    float up0 = 0.0f;
    float up1 = 0.0f;
    for (uint32_t block = lane; block < blockCount; block += laneCount) {
        float gScale = decode_e8m0_scale(gsRow[block]);
        float uScale = decode_e8m0_scale(usRow[block]);
        uint32_t base = block * 32u;
        device const float* x = xRow + base;
        uchar4 g0 = *(device const uchar4*)(gRow + base);
        uchar4 g1 = *(device const uchar4*)(gRow + base + 4u);
        uchar4 g2 = *(device const uchar4*)(gRow + base + 8u);
        uchar4 g3 = *(device const uchar4*)(gRow + base + 12u);
        uchar4 g4 = *(device const uchar4*)(gRow + base + 16u);
        uchar4 g5 = *(device const uchar4*)(gRow + base + 20u);
        uchar4 g6 = *(device const uchar4*)(gRow + base + 24u);
        uchar4 g7 = *(device const uchar4*)(gRow + base + 28u);
        uchar4 u0 = *(device const uchar4*)(uRow + base);
        uchar4 u1 = *(device const uchar4*)(uRow + base + 4u);
        uchar4 u2 = *(device const uchar4*)(uRow + base + 8u);
        uchar4 u3 = *(device const uchar4*)(uRow + base + 12u);
        uchar4 u4 = *(device const uchar4*)(uRow + base + 16u);
        uchar4 u5 = *(device const uchar4*)(uRow + base + 20u);
        uchar4 u6 = *(device const uchar4*)(uRow + base + 24u);
        uchar4 u7 = *(device const uchar4*)(uRow + base + 28u);
        float4 x0 = *(device const float4*)(x);
        float4 x1 = *(device const float4*)(x + 4u);
        float4 x2 = *(device const float4*)(x + 8u);
        float4 x3 = *(device const float4*)(x + 12u);
        float4 x4 = *(device const float4*)(x + 16u);
        float4 x5 = *(device const float4*)(x + 20u);
        float4 x6 = *(device const float4*)(x + 24u);
        float4 x7 = *(device const float4*)(x + 28u);
        // Two accumulator pairs per matrix: the 32 products of a block are a
        // dependent chain in one register otherwise ("DSV4.1 #17").
        float gateA = 0.0f;
        float gateB = 0.0f;
        float upA = 0.0f;
        float upB = 0.0f;
        gateA += unpack_e4m3(g0.x) * x0.x;
        gateB += unpack_e4m3(g0.y) * x0.y;
        upA += unpack_e4m3(u0.x) * x0.x;
        upB += unpack_e4m3(u0.y) * x0.y;
        gateA += unpack_e4m3(g0.z) * x0.z;
        gateB += unpack_e4m3(g0.w) * x0.w;
        upA += unpack_e4m3(u0.z) * x0.z;
        upB += unpack_e4m3(u0.w) * x0.w;
        gateA += unpack_e4m3(g1.x) * x1.x;
        gateB += unpack_e4m3(g1.y) * x1.y;
        upA += unpack_e4m3(u1.x) * x1.x;
        upB += unpack_e4m3(u1.y) * x1.y;
        gateA += unpack_e4m3(g1.z) * x1.z;
        gateB += unpack_e4m3(g1.w) * x1.w;
        upA += unpack_e4m3(u1.z) * x1.z;
        upB += unpack_e4m3(u1.w) * x1.w;
        gateA += unpack_e4m3(g2.x) * x2.x;
        gateB += unpack_e4m3(g2.y) * x2.y;
        upA += unpack_e4m3(u2.x) * x2.x;
        upB += unpack_e4m3(u2.y) * x2.y;
        gateA += unpack_e4m3(g2.z) * x2.z;
        gateB += unpack_e4m3(g2.w) * x2.w;
        upA += unpack_e4m3(u2.z) * x2.z;
        upB += unpack_e4m3(u2.w) * x2.w;
        gateA += unpack_e4m3(g3.x) * x3.x;
        gateB += unpack_e4m3(g3.y) * x3.y;
        upA += unpack_e4m3(u3.x) * x3.x;
        upB += unpack_e4m3(u3.y) * x3.y;
        gateA += unpack_e4m3(g3.z) * x3.z;
        gateB += unpack_e4m3(g3.w) * x3.w;
        upA += unpack_e4m3(u3.z) * x3.z;
        upB += unpack_e4m3(u3.w) * x3.w;
        gateA += unpack_e4m3(g4.x) * x4.x;
        gateB += unpack_e4m3(g4.y) * x4.y;
        upA += unpack_e4m3(u4.x) * x4.x;
        upB += unpack_e4m3(u4.y) * x4.y;
        gateA += unpack_e4m3(g4.z) * x4.z;
        gateB += unpack_e4m3(g4.w) * x4.w;
        upA += unpack_e4m3(u4.z) * x4.z;
        upB += unpack_e4m3(u4.w) * x4.w;
        gateA += unpack_e4m3(g5.x) * x5.x;
        gateB += unpack_e4m3(g5.y) * x5.y;
        upA += unpack_e4m3(u5.x) * x5.x;
        upB += unpack_e4m3(u5.y) * x5.y;
        gateA += unpack_e4m3(g5.z) * x5.z;
        gateB += unpack_e4m3(g5.w) * x5.w;
        upA += unpack_e4m3(u5.z) * x5.z;
        upB += unpack_e4m3(u5.w) * x5.w;
        gateA += unpack_e4m3(g6.x) * x6.x;
        gateB += unpack_e4m3(g6.y) * x6.y;
        upA += unpack_e4m3(u6.x) * x6.x;
        upB += unpack_e4m3(u6.y) * x6.y;
        gateA += unpack_e4m3(g6.z) * x6.z;
        gateB += unpack_e4m3(g6.w) * x6.w;
        upA += unpack_e4m3(u6.z) * x6.z;
        upB += unpack_e4m3(u6.w) * x6.w;
        gateA += unpack_e4m3(g7.x) * x7.x;
        gateB += unpack_e4m3(g7.y) * x7.y;
        upA += unpack_e4m3(u7.x) * x7.x;
        upB += unpack_e4m3(u7.y) * x7.y;
        gateA += unpack_e4m3(g7.z) * x7.z;
        gateB += unpack_e4m3(g7.w) * x7.w;
        upA += unpack_e4m3(u7.z) * x7.z;
        upB += unpack_e4m3(u7.w) * x7.w;
        gate0 += gateA * gScale;
        gate1 += gateB * gScale;
        up0 += upA * uScale;
        up1 += upB * uScale;
    }

    float gateTotal = simd_sum(gate0 + gate1);
    float upTotal = simd_sum(up0 + up1);
    if (laneCount <= 32u) {
        if (lane == 0u) {
            float gate = gateTotal;
            float up = upTotal;
            if (swigluLimit > 0.0f) {
                gate = min(gate, swigluLimit);
                up = clamp(up, -swigluLimit, swigluLimit);
            }
            outputVector[((uint64_t)tokenIdx * (uint64_t)outDim) + row]
                = (gate / (1.0f + exp(-gate))) * up;
        }
        return;
    }
    if (laneInSimd == 0u) {
        partials[simdIdx * 2u] = gateTotal;
        partials[simdIdx * 2u + 1u] = upTotal;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        float gate = 0.0f;
        float up = 0.0f;
        for (uint32_t group = 0; group < simdCount; ++group) {
            gate += partials[group * 2u];
            up += partials[group * 2u + 1u];
        }
        if (swigluLimit > 0.0f) {
            gate = min(gate, swigluLimit);
            up = clamp(up, -swigluLimit, swigluLimit);
        }
        outputVector[((uint64_t)tokenIdx * (uint64_t)outDim) + row]
            = (gate / (1.0f + exp(-gate))) * up;
    }
}

/// MSL Kernel: weighted E4M3 32x32 block-scaled down-projection, one threadgroup per
/// row.
///
/// The same move as `dsv41_fp8_block32_swiglu_gate_up_rows`, and the same reason: the
/// one-thread form walks a whole row per lane, and the shared expert's down
/// projection is the widest of its three matrices. Lane `l` covers blocks
/// `l, l + lanes, ...`; lane 0 adds the reduced total into the output row exactly as
/// the one-thread form does (`output[row] += routingWeight * total`), so the caller's
/// buffer ordering still folds the mixture.
///
/// Buffer indices match `dsv41_fp8_block32_down_accumulate`. `[[threadgroup(0)]]`
/// needs one float per 32 lanes.
kernel void dsv41_fp8_block32_down_accumulate_rows(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const float* activationVector [[buffer(2)]],
    device float* outputVector [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    constant float& routingWeight [[buffer(8)]],
    threadgroup float* partials [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (inDim == 0u || outDim == 0u || row >= outDim || (inDim % 32u) != 0u) return;

    uint32_t blockCount = inDim / 32u;
    uint32_t scaleRowBase = (row / 32u) * blockCount;
    device const uchar* wRow = rawWeightBuffer + weightOffset
        + ((uint64_t)row * (uint64_t)inDim);
    device const uchar* sRow = rawScaleBuffer + scaleOffset + scaleRowBase;

    float dot0 = 0.0f;
    float dot1 = 0.0f;
    for (uint32_t block = lane; block < blockCount; block += laneCount) {
        float blockScale = decode_e8m0_scale(sRow[block]);
        uint32_t base = block * 32u;
        device const float* x = activationVector + base;
        uchar4 w0 = *(device const uchar4*)(wRow + base);
        uchar4 w1 = *(device const uchar4*)(wRow + base + 4u);
        uchar4 w2 = *(device const uchar4*)(wRow + base + 8u);
        uchar4 w3 = *(device const uchar4*)(wRow + base + 12u);
        uchar4 w4 = *(device const uchar4*)(wRow + base + 16u);
        uchar4 w5 = *(device const uchar4*)(wRow + base + 20u);
        uchar4 w6 = *(device const uchar4*)(wRow + base + 24u);
        uchar4 w7 = *(device const uchar4*)(wRow + base + 28u);
        float4 x0 = *(device const float4*)(x);
        float4 x1 = *(device const float4*)(x + 4u);
        float4 x2 = *(device const float4*)(x + 8u);
        float4 x3 = *(device const float4*)(x + 12u);
        float4 x4 = *(device const float4*)(x + 16u);
        float4 x5 = *(device const float4*)(x + 20u);
        float4 x6 = *(device const float4*)(x + 24u);
        float4 x7 = *(device const float4*)(x + 28u);
        float low0 = 0.0f;
        float low1 = 0.0f;
        float high0 = 0.0f;
        float high1 = 0.0f;
        low0 += unpack_e4m3(w0.x) * x0.x;
        low1 += unpack_e4m3(w0.y) * x0.y;
        high0 += unpack_e4m3(w0.z) * x0.z;
        high1 += unpack_e4m3(w0.w) * x0.w;
        low0 += unpack_e4m3(w1.x) * x1.x;
        low1 += unpack_e4m3(w1.y) * x1.y;
        high0 += unpack_e4m3(w1.z) * x1.z;
        high1 += unpack_e4m3(w1.w) * x1.w;
        low0 += unpack_e4m3(w2.x) * x2.x;
        low1 += unpack_e4m3(w2.y) * x2.y;
        high0 += unpack_e4m3(w2.z) * x2.z;
        high1 += unpack_e4m3(w2.w) * x2.w;
        low0 += unpack_e4m3(w3.x) * x3.x;
        low1 += unpack_e4m3(w3.y) * x3.y;
        high0 += unpack_e4m3(w3.z) * x3.z;
        high1 += unpack_e4m3(w3.w) * x3.w;
        low0 += unpack_e4m3(w4.x) * x4.x;
        low1 += unpack_e4m3(w4.y) * x4.y;
        high0 += unpack_e4m3(w4.z) * x4.z;
        high1 += unpack_e4m3(w4.w) * x4.w;
        low0 += unpack_e4m3(w5.x) * x5.x;
        low1 += unpack_e4m3(w5.y) * x5.y;
        high0 += unpack_e4m3(w5.z) * x5.z;
        high1 += unpack_e4m3(w5.w) * x5.w;
        low0 += unpack_e4m3(w6.x) * x6.x;
        low1 += unpack_e4m3(w6.y) * x6.y;
        high0 += unpack_e4m3(w6.z) * x6.z;
        high1 += unpack_e4m3(w6.w) * x6.w;
        low0 += unpack_e4m3(w7.x) * x7.x;
        low1 += unpack_e4m3(w7.y) * x7.y;
        high0 += unpack_e4m3(w7.z) * x7.z;
        high1 += unpack_e4m3(w7.w) * x7.w;
        dot0 += (low0 + low1) * blockScale;
        dot1 += (high0 + high1) * blockScale;
    }

    float warpTotal = simd_sum(dot0 + dot1);
    if (laneCount <= 32u) {
        if (lane == 0u) outputVector[row] += routingWeight * warpTotal;
        return;
    }
    if (laneInSimd == 0u) partials[simdIdx] = warpTotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        float total = 0.0f;
        for (uint32_t group = 0; group < simdCount; ++group) {
            total += partials[group];
        }
        outputVector[row] += routingWeight * total;
    }
}

/// MSL Kernel: the fused gate+up of a block of positions, one threadgroup per row and
/// the row's weight requested ONCE.
///
/// `dsv41_fp8_block32_swiglu_gate_up_rows` carries a token axis, so a prefill block of
/// eight positions is eight threadgroups per row, each walking the same 5 KB of gate
/// and up bytes. The shared expert is the one weight in the mixture that EVERY position
/// of a block reads, so at a block that repetition IS the stage: `#72` measured it at
/// 3.66 ms/position, 22.6% of the mixture half, 390 GB/s, i.e. at the machine's ceiling
/// and therefore all of it redundant (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #72").
///
/// Here the position loop is inside the threadgroup, so the row's bytes are requested
/// once and the later positions' passes are served by the caches in front of DRAM. The
/// buffer indices are the `_rows` kernel's plus `slotCount` at 13, and the output is
/// `[slot][outDim]`, i.e. one swiglu row per position.
kernel void dsv41_fp8_block32_swiglu_gate_up_rows_slots(
    device const uchar* gateWeightBuffer [[buffer(0)]],
    device const uchar* gateScaleBuffer [[buffer(1)]],
    device const uchar* upWeightBuffer [[buffer(2)]],
    device const uchar* upScaleBuffer [[buffer(3)]],
    device const float* inputVector [[buffer(4)]],
    device float* outputVector [[buffer(5)]],
    constant uint64_t& gateWeightOffset [[buffer(6)]],
    constant uint64_t& gateScaleOffset [[buffer(7)]],
    constant uint64_t& upWeightOffset [[buffer(8)]],
    constant uint64_t& upScaleOffset [[buffer(9)]],
    constant uint32_t& inDim [[buffer(10)]],
    constant uint32_t& outDim [[buffer(11)]],
    constant float& swigluLimit [[buffer(12)]],
    constant uint32_t& slotCount [[buffer(13)]],
    threadgroup float* partials [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (inDim == 0u || outDim == 0u || row >= outDim || (inDim % 32u) != 0u) return;

    uint32_t blockCount = inDim / 32u;
    uint32_t scaleRowBase = (row / 32u) * blockCount;
    uint64_t rowByte = (uint64_t)row * (uint64_t)inDim;

    device const uchar* gRow = gateWeightBuffer + gateWeightOffset + rowByte;
    device const uchar* gsRow = gateScaleBuffer + gateScaleOffset + scaleRowBase;
    device const uchar* uRow = upWeightBuffer + upWeightOffset + rowByte;
    device const uchar* usRow = upScaleBuffer + upScaleOffset + scaleRowBase;

    for (uint32_t slot = 0u; slot < slotCount; ++slot) {
        device const float* xRow = inputVector + (uint64_t)slot * (uint64_t)inDim;
        float gate0 = 0.0f;
        float gate1 = 0.0f;
        float up0 = 0.0f;
        float up1 = 0.0f;
        for (uint32_t block = lane; block < blockCount; block += laneCount) {
            float gScale = decode_e8m0_scale(gsRow[block]);
            float uScale = decode_e8m0_scale(usRow[block]);
            uint32_t base = block * 32u;
            device const float* x = xRow + base;
            uchar4 g0 = *(device const uchar4*)(gRow + base);
            uchar4 g1 = *(device const uchar4*)(gRow + base + 4u);
            uchar4 g2 = *(device const uchar4*)(gRow + base + 8u);
            uchar4 g3 = *(device const uchar4*)(gRow + base + 12u);
            uchar4 g4 = *(device const uchar4*)(gRow + base + 16u);
            uchar4 g5 = *(device const uchar4*)(gRow + base + 20u);
            uchar4 g6 = *(device const uchar4*)(gRow + base + 24u);
            uchar4 g7 = *(device const uchar4*)(gRow + base + 28u);
            uchar4 u0 = *(device const uchar4*)(uRow + base);
            uchar4 u1 = *(device const uchar4*)(uRow + base + 4u);
            uchar4 u2 = *(device const uchar4*)(uRow + base + 8u);
            uchar4 u3 = *(device const uchar4*)(uRow + base + 12u);
            uchar4 u4 = *(device const uchar4*)(uRow + base + 16u);
            uchar4 u5 = *(device const uchar4*)(uRow + base + 20u);
            uchar4 u6 = *(device const uchar4*)(uRow + base + 24u);
            uchar4 u7 = *(device const uchar4*)(uRow + base + 28u);
            float4 x0 = *(device const float4*)(x);
            float4 x1 = *(device const float4*)(x + 4u);
            float4 x2 = *(device const float4*)(x + 8u);
            float4 x3 = *(device const float4*)(x + 12u);
            float4 x4 = *(device const float4*)(x + 16u);
            float4 x5 = *(device const float4*)(x + 20u);
            float4 x6 = *(device const float4*)(x + 24u);
            float4 x7 = *(device const float4*)(x + 28u);
            float gateA = 0.0f;
            float gateB = 0.0f;
            float upA = 0.0f;
            float upB = 0.0f;
            gateA += unpack_e4m3(g0.x) * x0.x;
            gateB += unpack_e4m3(g0.y) * x0.y;
            upA += unpack_e4m3(u0.x) * x0.x;
            upB += unpack_e4m3(u0.y) * x0.y;
            gateA += unpack_e4m3(g0.z) * x0.z;
            gateB += unpack_e4m3(g0.w) * x0.w;
            upA += unpack_e4m3(u0.z) * x0.z;
            upB += unpack_e4m3(u0.w) * x0.w;
            gateA += unpack_e4m3(g1.x) * x1.x;
            gateB += unpack_e4m3(g1.y) * x1.y;
            upA += unpack_e4m3(u1.x) * x1.x;
            upB += unpack_e4m3(u1.y) * x1.y;
            gateA += unpack_e4m3(g1.z) * x1.z;
            gateB += unpack_e4m3(g1.w) * x1.w;
            upA += unpack_e4m3(u1.z) * x1.z;
            upB += unpack_e4m3(u1.w) * x1.w;
            gateA += unpack_e4m3(g2.x) * x2.x;
            gateB += unpack_e4m3(g2.y) * x2.y;
            upA += unpack_e4m3(u2.x) * x2.x;
            upB += unpack_e4m3(u2.y) * x2.y;
            gateA += unpack_e4m3(g2.z) * x2.z;
            gateB += unpack_e4m3(g2.w) * x2.w;
            upA += unpack_e4m3(u2.z) * x2.z;
            upB += unpack_e4m3(u2.w) * x2.w;
            gateA += unpack_e4m3(g3.x) * x3.x;
            gateB += unpack_e4m3(g3.y) * x3.y;
            upA += unpack_e4m3(u3.x) * x3.x;
            upB += unpack_e4m3(u3.y) * x3.y;
            gateA += unpack_e4m3(g3.z) * x3.z;
            gateB += unpack_e4m3(g3.w) * x3.w;
            upA += unpack_e4m3(u3.z) * x3.z;
            upB += unpack_e4m3(u3.w) * x3.w;
            gateA += unpack_e4m3(g4.x) * x4.x;
            gateB += unpack_e4m3(g4.y) * x4.y;
            upA += unpack_e4m3(u4.x) * x4.x;
            upB += unpack_e4m3(u4.y) * x4.y;
            gateA += unpack_e4m3(g4.z) * x4.z;
            gateB += unpack_e4m3(g4.w) * x4.w;
            upA += unpack_e4m3(u4.z) * x4.z;
            upB += unpack_e4m3(u4.w) * x4.w;
            gateA += unpack_e4m3(g5.x) * x5.x;
            gateB += unpack_e4m3(g5.y) * x5.y;
            upA += unpack_e4m3(u5.x) * x5.x;
            upB += unpack_e4m3(u5.y) * x5.y;
            gateA += unpack_e4m3(g5.z) * x5.z;
            gateB += unpack_e4m3(g5.w) * x5.w;
            upA += unpack_e4m3(u5.z) * x5.z;
            upB += unpack_e4m3(u5.w) * x5.w;
            gateA += unpack_e4m3(g6.x) * x6.x;
            gateB += unpack_e4m3(g6.y) * x6.y;
            upA += unpack_e4m3(u6.x) * x6.x;
            upB += unpack_e4m3(u6.y) * x6.y;
            gateA += unpack_e4m3(g6.z) * x6.z;
            gateB += unpack_e4m3(g6.w) * x6.w;
            upA += unpack_e4m3(u6.z) * x6.z;
            upB += unpack_e4m3(u6.w) * x6.w;
            gateA += unpack_e4m3(g7.x) * x7.x;
            gateB += unpack_e4m3(g7.y) * x7.y;
            upA += unpack_e4m3(u7.x) * x7.x;
            upB += unpack_e4m3(u7.y) * x7.y;
            gateA += unpack_e4m3(g7.z) * x7.z;
            gateB += unpack_e4m3(g7.w) * x7.w;
            upA += unpack_e4m3(u7.z) * x7.z;
            upB += unpack_e4m3(u7.w) * x7.w;
            gate0 += gateA * gScale;
            gate1 += gateB * gScale;
            up0 += upA * uScale;
            up1 += upB * uScale;
        }

        float gateTotal = simd_sum(gate0 + gate1);
        float upTotal = simd_sum(up0 + up1);
        if (laneCount <= 32u) {
            if (lane == 0u) {
                float gate = gateTotal;
                float up = upTotal;
                if (swigluLimit > 0.0f) {
                    gate = min(gate, swigluLimit);
                    up = clamp(up, -swigluLimit, swigluLimit);
                }
                outputVector[((uint64_t)slot * (uint64_t)outDim) + row]
                    = (gate / (1.0f + exp(-gate))) * up;
            }
            continue;
        }
        if (laneInSimd == 0u) {
            partials[simdIdx * 2u] = gateTotal;
            partials[simdIdx * 2u + 1u] = upTotal;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            uint32_t simdCount = (laneCount + 31u) / 32u;
            float gate = 0.0f;
            float up = 0.0f;
            for (uint32_t group = 0; group < simdCount; ++group) {
                gate += partials[group * 2u];
                up += partials[group * 2u + 1u];
            }
            if (swigluLimit > 0.0f) {
                gate = min(gate, swigluLimit);
                up = clamp(up, -swigluLimit, swigluLimit);
            }
            outputVector[((uint64_t)slot * (uint64_t)outDim) + row]
                = (gate / (1.0f + exp(-gate))) * up;
        }
        // The next position must not overwrite `partials` while lane 0 is still
        // reading them: this is the barrier whose absence once made a reduction read
        // the following call's partials (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #31").
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/// MSL Kernel: the weighted down-projection of a block of positions, one threadgroup
/// per row and the row's weight requested ONCE.
///
/// The same move as `dsv41_fp8_block32_swiglu_gate_up_rows_slots`, for the same stage:
/// the shared expert's down matrix is the widest of its three, and at a block it was
/// read once per position. Buffer indices match
/// `dsv41_fp8_block32_down_accumulate_rows` plus `slotCount` at 9; lane 0 accumulates
/// into `output[slot][row]` exactly as the `_rows` form accumulates into `output[row]`,
/// so the caller's buffer ordering still folds the mixture.
kernel void dsv41_fp8_block32_down_accumulate_rows_slots(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const float* activationVector [[buffer(2)]],
    device float* outputVector [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    constant float& routingWeight [[buffer(8)]],
    constant uint32_t& slotCount [[buffer(9)]],
    threadgroup float* partials [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (inDim == 0u || outDim == 0u || row >= outDim || (inDim % 32u) != 0u) return;

    uint32_t blockCount = inDim / 32u;
    uint32_t scaleRowBase = (row / 32u) * blockCount;
    device const uchar* wRow = rawWeightBuffer + weightOffset
        + ((uint64_t)row * (uint64_t)inDim);
    device const uchar* sRow = rawScaleBuffer + scaleOffset + scaleRowBase;

    for (uint32_t slot = 0u; slot < slotCount; ++slot) {
        device const float* xRow = activationVector + (uint64_t)slot * (uint64_t)inDim;
        float dot0 = 0.0f;
        float dot1 = 0.0f;
        for (uint32_t block = lane; block < blockCount; block += laneCount) {
            float blockScale = decode_e8m0_scale(sRow[block]);
            uint32_t base = block * 32u;
            device const float* x = xRow + base;
            uchar4 w0 = *(device const uchar4*)(wRow + base);
            uchar4 w1 = *(device const uchar4*)(wRow + base + 4u);
            uchar4 w2 = *(device const uchar4*)(wRow + base + 8u);
            uchar4 w3 = *(device const uchar4*)(wRow + base + 12u);
            uchar4 w4 = *(device const uchar4*)(wRow + base + 16u);
            uchar4 w5 = *(device const uchar4*)(wRow + base + 20u);
            uchar4 w6 = *(device const uchar4*)(wRow + base + 24u);
            uchar4 w7 = *(device const uchar4*)(wRow + base + 28u);
            float4 x0 = *(device const float4*)(x);
            float4 x1 = *(device const float4*)(x + 4u);
            float4 x2 = *(device const float4*)(x + 8u);
            float4 x3 = *(device const float4*)(x + 12u);
            float4 x4 = *(device const float4*)(x + 16u);
            float4 x5 = *(device const float4*)(x + 20u);
            float4 x6 = *(device const float4*)(x + 24u);
            float4 x7 = *(device const float4*)(x + 28u);
            float low0 = 0.0f;
            float low1 = 0.0f;
            float high0 = 0.0f;
            float high1 = 0.0f;
            low0 += unpack_e4m3(w0.x) * x0.x;
            low1 += unpack_e4m3(w0.y) * x0.y;
            high0 += unpack_e4m3(w0.z) * x0.z;
            high1 += unpack_e4m3(w0.w) * x0.w;
            low0 += unpack_e4m3(w1.x) * x1.x;
            low1 += unpack_e4m3(w1.y) * x1.y;
            high0 += unpack_e4m3(w1.z) * x1.z;
            high1 += unpack_e4m3(w1.w) * x1.w;
            low0 += unpack_e4m3(w2.x) * x2.x;
            low1 += unpack_e4m3(w2.y) * x2.y;
            high0 += unpack_e4m3(w2.z) * x2.z;
            high1 += unpack_e4m3(w2.w) * x2.w;
            low0 += unpack_e4m3(w3.x) * x3.x;
            low1 += unpack_e4m3(w3.y) * x3.y;
            high0 += unpack_e4m3(w3.z) * x3.z;
            high1 += unpack_e4m3(w3.w) * x3.w;
            low0 += unpack_e4m3(w4.x) * x4.x;
            low1 += unpack_e4m3(w4.y) * x4.y;
            high0 += unpack_e4m3(w4.z) * x4.z;
            high1 += unpack_e4m3(w4.w) * x4.w;
            low0 += unpack_e4m3(w5.x) * x5.x;
            low1 += unpack_e4m3(w5.y) * x5.y;
            high0 += unpack_e4m3(w5.z) * x5.z;
            high1 += unpack_e4m3(w5.w) * x5.w;
            low0 += unpack_e4m3(w6.x) * x6.x;
            low1 += unpack_e4m3(w6.y) * x6.y;
            high0 += unpack_e4m3(w6.z) * x6.z;
            high1 += unpack_e4m3(w6.w) * x6.w;
            low0 += unpack_e4m3(w7.x) * x7.x;
            low1 += unpack_e4m3(w7.y) * x7.y;
            high0 += unpack_e4m3(w7.z) * x7.z;
            high1 += unpack_e4m3(w7.w) * x7.w;
            dot0 += (low0 + low1) * blockScale;
            dot1 += (high0 + high1) * blockScale;
        }

        float warpTotal = simd_sum(dot0 + dot1);
        if (laneCount <= 32u) {
            if (lane == 0u) {
                outputVector[((uint64_t)slot * (uint64_t)outDim) + row]
                    += routingWeight * warpTotal;
            }
            continue;
        }
        if (laneInSimd == 0u) partials[simdIdx] = warpTotal;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            uint32_t simdCount = (laneCount + 31u) / 32u;
            float total = 0.0f;
            for (uint32_t group = 0; group < simdCount; ++group) {
                total += partials[group];
            }
            outputVector[((uint64_t)slot * (uint64_t)outDim) + row]
                += routingWeight * total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/// MSL Kernel: `dsv41_vision_rope_split_f32` -- the vision tower's per-token rotary
/// and head split, done once per block instead of once per attention dispatch.
///
/// The tower keeps q, k and v interleaved in one `3 * hidden` row per patch token,
/// and the rotation is per token and shared by every head. Attention wants one
/// contiguous `headDim` record per (head, token), because a lane walks a key row
/// end to end; this kernel writes that layout, applying the split-half rotation
/// `apply_rotary` applies on the host:
///
///     out[i]        = x[i] * cos[i] - x[half + i] * sin[i]
///     out[half + i] = x[half + i] * cos[i] + x[i] * sin[i]
///
/// One thread owns one (token, head, pair), so a pair's two halves are written by
/// the same thread and no cross-thread ordering is needed.
kernel void dsv41_vision_rope_split_f32(
    device const float* qkvBuffer [[buffer(0)]],      // [tokens, 3 * hidden]
    device const float* cosineBuffer [[buffer(1)]],   // [tokens, ropeDim]
    device const float* sineBuffer [[buffer(2)]],     // [tokens, ropeDim]
    device float* queryPlane [[buffer(3)]],           // [heads, tokens, headDim]
    device float* keyPlane [[buffer(4)]],             // [heads, tokens, headDim]
    device float* valuePlane [[buffer(5)]],           // [heads, tokens, headDim]
    constant uint32_t& tokens [[buffer(6)]],
    constant uint32_t& heads [[buffer(7)]],
    constant uint32_t& headDim [[buffer(8)]],
    constant uint32_t& ropeDim [[buffer(9)]],
    uint2 position [[thread_position_in_grid]]
) {
    uint32_t halfDim = headDim / 2u;
    uint32_t pair = position.x;
    uint32_t tokenHead = position.y;
    if (halfDim == 0u || pair >= halfDim || tokenHead >= tokens * heads) return;

    uint32_t head = tokenHead % heads;
    uint32_t token = tokenHead / heads;
    uint32_t hidden = heads * headDim;
    uint64_t sourceBase = (uint64_t)token * (uint64_t)(3u * hidden)
        + (uint64_t)head * headDim;
    uint64_t destinationBase = ((uint64_t)head * tokens + token) * headDim;

    float q0 = qkvBuffer[sourceBase + pair];
    float q1 = qkvBuffer[sourceBase + halfDim + pair];
    float k0 = qkvBuffer[sourceBase + hidden + pair];
    float k1 = qkvBuffer[sourceBase + hidden + halfDim + pair];
    float v0 = qkvBuffer[sourceBase + 2u * hidden + pair];
    float v1 = qkvBuffer[sourceBase + 2u * hidden + halfDim + pair];

    // `ropeDim` is the width of an angle row; a pair past it has no angles and is
    // copied through, which is the host rule's "this token does not rotate".
    if (pair < ropeDim) {
        float cosine = cosineBuffer[(uint64_t)token * ropeDim + pair];
        float sine = sineBuffer[(uint64_t)token * ropeDim + pair];
        float rotatedQ0 = q0 * cosine - q1 * sine;
        float rotatedQ1 = q1 * cosine + q0 * sine;
        float rotatedK0 = k0 * cosine - k1 * sine;
        float rotatedK1 = k1 * cosine + k0 * sine;
        q0 = rotatedQ0;
        q1 = rotatedQ1;
        k0 = rotatedK0;
        k1 = rotatedK1;
    }

    queryPlane[destinationBase + pair] = q0;
    queryPlane[destinationBase + halfDim + pair] = q1;
    keyPlane[destinationBase + pair] = k0;
    keyPlane[destinationBase + halfDim + pair] = k1;
    valuePlane[destinationBase + pair] = v0;
    valuePlane[destinationBase + halfDim + pair] = v1;
}

/// MSL Kernel: `dsv41_vision_attention_f32` -- the tower's bidirectional attention
/// over every patch token, one SIMD group per (head, query token).
///
/// The tower's attention is the quadratic term: 8,649 patch tokens at the largest
/// admissible image is 74.8 million (query, key) pairs per head per block, and
/// softmax over the full row means a score matrix per head would be 299 MB. So this
/// is the flash-attention shape, in 32-key tiles: one lane owns one key of the tile
/// for the dot product, the tile's maximum and sum are reduced across the group, and
/// each lane's weight is broadcast so every lane can fold all 32 value rows into the
/// two output dimensions it owns. The running maximum and denominator are uniform
/// (both reductions return to every lane), and a new tile maximum rescales the two
/// lane-local accumulators; no score row is stored and no dot product is computed
/// twice. The tower is bidirectional, so there is no causal mask and no window.
///
/// `headDim <= 64` because a lane owns two output dimensions (`lane` and
/// `lane + 32`), which is the published 1024 / 16 shape and leaves the second
/// accumulator unused at narrower heads. The host validates the bound.
#define DSV41_VISION_HEAD_DIM_MAX 64u
// The threadgroup width is a dispatch-time choice up to this many SIMD groups, so one
// kernel can be swept (4, 8 and 16 queries per group) without a second source.
#define DSV41_VISION_QUERIES_PER_GROUP 16u

kernel void dsv41_vision_attention_f32(
    device const float* queryPlane [[buffer(0)]],     // [heads, tokens, headDim]
    device const float* keyPlane [[buffer(1)]],       // [heads, tokens, headDim]
    device const float* valuePlane [[buffer(2)]],     // [heads, tokens, headDim]
    device float* outputBuffer [[buffer(3)]],         // [tokens, heads, headDim]
    constant uint32_t& tokens [[buffer(4)]],
    constant uint32_t& heads [[buffer(5)]],
    constant uint32_t& headDim [[buffer(6)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    uint32_t simdCount = laneCount / 32u;
    if (simdCount == 0u || simdCount > DSV41_VISION_QUERIES_PER_GROUP) return;
    if (headDim == 0u || headDim > DSV41_VISION_HEAD_DIM_MAX) return;
    uint32_t queryBlocks = (tokens + simdCount - 1u) / simdCount;
    if (groupIdx >= heads * queryBlocks) return;

    uint32_t headIdx = groupIdx / queryBlocks;
    uint32_t blockIdx = groupIdx - headIdx * queryBlocks;
    uint32_t queryIdx = blockIdx * simdCount + simdIdx;
    if (queryIdx >= tokens) return;

    float invSqrt = rsqrt((float)headDim);
    // Two output dimensions per lane: `laneInSimd` and `laneInSimd + 32`. A head
    // narrower than 32 leaves lanes with no dimension at all, and writing through
    // such a lane would land in the next head's row, so both slots are guarded.
    bool hasFirstDimension = laneInSimd < headDim;
    bool hasSecondDimension = (laneInSimd + 32u) < headDim;
    // Every lane of the group reads the same query row at the same offset, so this
    // is a uniform load that the L1 serves as a broadcast; the row is not staged in
    // threadgroup memory, because 64 values per group are cheaper to re-read than to
    // synchronize a copy.
    uint64_t headBase = (uint64_t)headIdx * tokens * headDim;
    device const float* queryHead = queryPlane + headBase + (uint64_t)queryIdx * headDim;

    // A 32-key tile per step. The dot product needs one lane per key, while the
    // value sum needs one lane per output dimension; a tile is what lets both be
    // true at once. The tile's 32 scores are reduced to a maximum and a sum, and
    // each lane's weight is broadcast so every lane can fold all 32 value rows into
    // its two dimensions. Without the broadcast the output dimensions would have to
    // be summed ACROSS lanes, which mixes dimension `l` with dimension `m`.
    float runningMax = -1.0e30f;
    float runningSum = 0.0f;
    float accumulatorA = 0.0f;
    float accumulatorB = 0.0f;
    for (uint32_t tileBase = 0; tileBase < tokens; tileBase += 32u) {
        uint32_t keyIdx = tileBase + laneInSimd;
        bool inRange = keyIdx < tokens;
        float score = -1.0e30f;
        if (inRange) {
            device const float* keyRow = keyPlane + headBase + (uint64_t)keyIdx * headDim;
            // Four accumulators, because `dot += q * k` is a `headDim`-long chain of
            // dependent FMAs and that chain, not bandwidth, was what the text tower's
            // attention paid for ("DSV4.1 #17").
            float d0 = 0.0f;
            float d1 = 0.0f;
            float d2 = 0.0f;
            float d3 = 0.0f;
            uint32_t dim = 0u;
            for (; dim + 3u < headDim; dim += 4u) {
                d0 += queryHead[dim] * keyRow[dim];
                d1 += queryHead[dim + 1u] * keyRow[dim + 1u];
                d2 += queryHead[dim + 2u] * keyRow[dim + 2u];
                d3 += queryHead[dim + 3u] * keyRow[dim + 3u];
            }
            for (; dim < headDim; ++dim) {
                d0 += queryHead[dim] * keyRow[dim];
            }
            score = ((d0 + d1) + (d2 + d3)) * invSqrt;
        }

        // Online softmax, one step per tile. `simd_max` and `simd_sum` return their
        // result to every lane, so the running maximum, the rescale factor and the
        // denominator are uniform across the group; only the two value accumulators
        // stay lane-local.
        float tileMax = simd_max(score);
        float newMax = max(runningMax, tileMax);
        float correction = exp(runningMax - newMax);
        runningSum *= correction;
        accumulatorA *= correction;
        accumulatorB *= correction;
        float weight = inRange ? exp(score - newMax) : 0.0f;
        runningSum += simd_sum(weight);
        for (uint32_t index = 0u; index < 32u; ++index) {
            uint32_t key = tileBase + index;
            if (key >= tokens) break;
            float tileWeight = simd_shuffle(weight, (ushort)index);
            device const float* valueRow = valuePlane + headBase + (uint64_t)key * headDim;
            if (hasFirstDimension) {
                accumulatorA += tileWeight * valueRow[laneInSimd];
            }
            if (hasSecondDimension) {
                accumulatorB += tileWeight * valueRow[laneInSimd + 32u];
            }
        }
        runningMax = newMax;
    }

    float inverse = runningSum > 0.0f ? 1.0f / runningSum : 0.0f;

    uint64_t outputBase = ((uint64_t)queryIdx * heads + headIdx) * headDim;
    if (hasFirstDimension) {
        outputBuffer[outputBase + laneInSimd] = accumulatorA * inverse;
    }
    if (hasSecondDimension) {
        outputBuffer[outputBase + laneInSimd + 32u] = accumulatorB * inverse;
    }
}

// MARK: - DeepSeek-V4.1 vision tower: the same attention with its key tile staged

/// MSL Kernel: `dsv41_vision_attention_staged_f32` -- the tower's attention with the
/// 32-key tile staged in threadgroup memory.
///
/// This exists because the kernel above reads its keys badly, not because it computes
/// them badly. A lane owns one key of the tile and walks that key's whole row, so at
/// any one load instruction the 32 lanes of a SIMD group are `headDim` floats apart:
/// each load spreads over 32 cache lines to use 128 bytes of them. Those bytes are all
/// consumed eventually, so the traffic is not wasted, but every load costs 32 memory
/// transactions instead of two, and that is what holds the stage at ~1.56 TFLOP/s.
///
/// Staging turns it into one coalesced read of the tile (`idx = key * headDim + dim`,
/// contiguous per warp) per THREADGROUP rather than per SIMD group, and then the dot
/// product reads threadgroup memory. The tile row is padded by `keyStride = headDim +
/// 1` because adjacent lanes read rows `headDim` apart, and a stride that is a multiple
/// of the bank count puts all 32 lanes in one bank; an even `headDim` (the host
/// validates it) makes the padded stride odd and the access conflict-free.
///
/// The value plane is NOT staged: its fold already reads `valueRow[laneInSimd]` and
/// `valueRow[laneInSimd + 32]`, which is 32 consecutive floats per load, i.e. one
/// coalesced transaction, and staging it would only buy L1 reuse.
///
/// Two barriers per tile, and both are required: the first publishes the staged tile
/// to the other SIMD groups, the second stops a fast group from overwriting the tile
/// for the next step while a slow group is still reading this one. A SIMD group that
/// owns no query (`queryIdx >= tokens`) still walks the staging loop and both
/// barriers, because a threadgroup-wide barrier cannot be crossed conditionally.
#define DSV41_VISION_STAGED_TILE 32u

kernel void dsv41_vision_attention_staged_f32(
    device const float* queryPlane [[buffer(0)]],     // [heads, tokens, headDim]
    device const float* keyPlane [[buffer(1)]],       // [heads, tokens, headDim]
    device const float* valuePlane [[buffer(2)]],     // [heads, tokens, headDim]
    device float* outputBuffer [[buffer(3)]],         // [tokens, heads, headDim]
    constant uint32_t& tokens [[buffer(4)]],
    constant uint32_t& heads [[buffer(5)]],
    constant uint32_t& headDim [[buffer(6)]],
    constant uint32_t& keyStride [[buffer(7)]],       // headDim + 1, the padded tile row
    threadgroup float* keyTile [[threadgroup(0)]],    // [tile, keyStride]
    uint groupIdx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    uint32_t simdCount = laneCount / 32u;
    if (simdCount == 0u || simdCount > DSV41_VISION_QUERIES_PER_GROUP) return;
    if (headDim == 0u || headDim > DSV41_VISION_HEAD_DIM_MAX) return;
    uint32_t queryBlocks = (tokens + simdCount - 1u) / simdCount;
    if (groupIdx >= heads * queryBlocks) return;

    uint32_t headIdx = groupIdx / queryBlocks;
    uint32_t blockIdx = groupIdx - headIdx * queryBlocks;
    uint32_t queryIdx = blockIdx * simdCount + simdIdx;
    // Not an early return: the staging loop and its barriers are threadgroup-wide.
    bool active = queryIdx < tokens;

    float invSqrt = rsqrt((float)headDim);
    bool hasFirstDimension = laneInSimd < headDim;
    bool hasSecondDimension = (laneInSimd + 32u) < headDim;
    uint64_t headBase = (uint64_t)headIdx * tokens * headDim;
    device const float* queryHead = queryPlane + headBase + (uint64_t)queryIdx * headDim;

    float runningMax = -1.0e30f;
    float runningSum = 0.0f;
    float accumulatorA = 0.0f;
    float accumulatorB = 0.0f;
    uint32_t tileCount = DSV41_VISION_STAGED_TILE * headDim;
    for (uint32_t tileBase = 0; tileBase < tokens; tileBase += DSV41_VISION_STAGED_TILE) {
        // Coalesced staging: consecutive `idx` walk one key's row, and only the write
        // strides. A tile past the end of the sequence is zero-filled so a ragged
        // token count needs no separate path.
        for (uint32_t idx = lane; idx < tileCount; idx += laneCount) {
            uint32_t key = idx / headDim;
            uint32_t dim = idx - key * headDim;
            uint32_t source = tileBase + key;
            keyTile[key * keyStride + dim] =
                source < tokens ? keyPlane[headBase + (uint64_t)source * headDim + dim] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t keyIdx = tileBase + laneInSimd;
        float score = -1.0e30f;
        if (active && keyIdx < tokens) {
            threadgroup const float* keyRow = keyTile + laneInSimd * keyStride;
            float d0 = 0.0f;
            float d1 = 0.0f;
            float d2 = 0.0f;
            float d3 = 0.0f;
            uint32_t dim = 0u;
            for (; dim + 3u < headDim; dim += 4u) {
                d0 += queryHead[dim] * keyRow[dim];
                d1 += queryHead[dim + 1u] * keyRow[dim + 1u];
                d2 += queryHead[dim + 2u] * keyRow[dim + 2u];
                d3 += queryHead[dim + 3u] * keyRow[dim + 3u];
            }
            for (; dim < headDim; ++dim) {
                d0 += queryHead[dim] * keyRow[dim];
            }
            score = ((d0 + d1) + (d2 + d3)) * invSqrt;
        }

        float tileMax = simd_max(score);
        float newMax = max(runningMax, tileMax);
        float correction = exp(runningMax - newMax);
        runningSum *= correction;
        accumulatorA *= correction;
        accumulatorB *= correction;
        bool inRange = keyIdx < tokens;
        float weight = (active && inRange) ? exp(score - newMax) : 0.0f;
        runningSum += simd_sum(weight);
        if (active) {
            for (uint32_t index = 0u; index < DSV41_VISION_STAGED_TILE; ++index) {
                uint32_t key = tileBase + index;
                if (key >= tokens) break;
                float tileWeight = simd_shuffle(weight, (ushort)index);
                device const float* valueRow = valuePlane + headBase + (uint64_t)key * headDim;
                if (hasFirstDimension) {
                    accumulatorA += tileWeight * valueRow[laneInSimd];
                }
                if (hasSecondDimension) {
                    accumulatorB += tileWeight * valueRow[laneInSimd + 32u];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        runningMax = newMax;
    }

    if (!active) return;
    float inverse = runningSum > 0.0f ? 1.0f / runningSum : 0.0f;

    uint64_t outputBase = ((uint64_t)queryIdx * heads + headIdx) * headDim;
    if (hasFirstDimension) {
        outputBuffer[outputBase + laneInSimd] = accumulatorA * inverse;
    }
    if (hasSecondDimension) {
        outputBuffer[outputBase + laneInSimd + 32u] = accumulatorB * inverse;
    }
}

/// MSL Kernel: `dsv41_vision_attention_probe_f32` -- the ablation the staged-tile
/// measurement needed, and nothing else uses it.
///
/// "DSV4.1 #44" measured the two shapes above and found the staged key tile 18% SLOWER
/// than the direct one and the threadgroup width irrelevant, which rules out the two
/// explanations the kernel was written for (load coalescing and query-group sharing)
/// without naming what does cost the time. So the stage's two halves are timed
/// separately: `mode` 0 runs the dot product and the row softmax and skips the value
/// fold, `mode` 1 runs the fold over a synthetic score and skips the dot, and `mode` 2
/// runs both and reproduces `dsv41_vision_attention_f32` bit for bit (the measurement
/// asserts it, so a probe cannot win by computing less than it says). `mode` 3 and 4
/// exist because a reshaped fold (a `float2` pair per lane, four accumulators) measured
/// only 1.02x: they are fold-only arms with the broadcast removed and with the second
/// half of each row removed, so the fold's shuffles and its loads are priced apart.
kernel void dsv41_vision_attention_probe_f32(
    device const float* queryPlane [[buffer(0)]],
    device const float* keyPlane [[buffer(1)]],
    device const float* valuePlane [[buffer(2)]],
    device float* outputBuffer [[buffer(3)]],
    constant uint32_t& tokens [[buffer(4)]],
    constant uint32_t& heads [[buffer(5)]],
    constant uint32_t& headDim [[buffer(6)]],
    constant uint32_t& mode [[buffer(7)]],            // 0 dot+softmax, 1 fold, 2 both
    uint groupIdx [[threadgroup_position_in_grid]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    uint32_t simdCount = laneCount / 32u;
    if (simdCount == 0u || simdCount > DSV41_VISION_QUERIES_PER_GROUP) return;
    if (headDim == 0u || headDim > DSV41_VISION_HEAD_DIM_MAX) return;
    uint32_t queryBlocks = (tokens + simdCount - 1u) / simdCount;
    if (groupIdx >= heads * queryBlocks) return;

    uint32_t headIdx = groupIdx / queryBlocks;
    uint32_t blockIdx = groupIdx - headIdx * queryBlocks;
    uint32_t queryIdx = blockIdx * simdCount + simdIdx;
    if (queryIdx >= tokens) return;

    bool runDot = mode == 0u || mode == 2u;
    bool runFold = mode != 0u;
    float invSqrt = rsqrt((float)headDim);
    bool hasFirstDimension = laneInSimd < headDim;
    bool hasSecondDimension = (laneInSimd + 32u) < headDim;
    uint64_t headBase = (uint64_t)headIdx * tokens * headDim;
    device const float* queryHead = queryPlane + headBase + (uint64_t)queryIdx * headDim;

    float runningMax = -1.0e30f;
    float runningSum = 0.0f;
    float accumulatorA = 0.0f;
    float accumulatorB = 0.0f;
    for (uint32_t tileBase = 0; tileBase < tokens; tileBase += 32u) {
        uint32_t keyIdx = tileBase + laneInSimd;
        bool inRange = keyIdx < tokens;
        float score = -1.0e30f;
        if (runDot && inRange) {
            device const float* keyRow = keyPlane + headBase + (uint64_t)keyIdx * headDim;
            float d0 = 0.0f;
            float d1 = 0.0f;
            float d2 = 0.0f;
            float d3 = 0.0f;
            uint32_t dim = 0u;
            for (; dim + 3u < headDim; dim += 4u) {
                d0 += queryHead[dim] * keyRow[dim];
                d1 += queryHead[dim + 1u] * keyRow[dim + 1u];
                d2 += queryHead[dim + 2u] * keyRow[dim + 2u];
                d3 += queryHead[dim + 3u] * keyRow[dim + 3u];
            }
            for (; dim < headDim; ++dim) {
                d0 += queryHead[dim] * keyRow[dim];
            }
            score = ((d0 + d1) + (d2 + d3)) * invSqrt;
        } else if (runFold && inRange) {
            // A plausible score of the same scale as a real one, so the softmax and the
            // fold see real weights and no denormal or infinite shortcut appears.
            score = (float)(keyIdx % 17u) * 0.05f - 0.4f;
        }

        float tileMax = simd_max(score);
        float newMax = max(runningMax, tileMax);
        float correction = exp(runningMax - newMax);
        runningSum *= correction;
        accumulatorA *= correction;
        accumulatorB *= correction;
        float weight = inRange ? exp(score - newMax) : 0.0f;
        runningSum += simd_sum(weight);
        if (runFold) {
            for (uint32_t index = 0u; index < 32u; ++index) {
                uint32_t key = tileBase + index;
                if (key >= tokens) break;
                // mode 3 drops the broadcast and mode 4 drops the second half of the
                // row, which is how the fold's shuffles and its loads are priced apart.
                // Both compute the wrong answer on purpose.
                float tileWeight = mode == 3u
                    ? weight
                    : simd_shuffle(weight, (ushort)index);
                device const float* valueRow = valuePlane + headBase + (uint64_t)key * headDim;
                if (hasFirstDimension) {
                    accumulatorA += tileWeight * valueRow[laneInSimd];
                }
                if (hasSecondDimension && mode != 4u) {
                    accumulatorB += tileWeight * valueRow[laneInSimd + 32u];
                }
            }
        }
        runningMax = newMax;
    }

    float inverse = runningSum > 0.0f ? 1.0f / runningSum : 0.0f;
    uint64_t outputBase = ((uint64_t)queryIdx * heads + headIdx) * headDim;
    // Without the fold the accumulators are still written, from the denominator, so the
    // dot half cannot be optimized away for having no consumer.
    if (!runFold) {
        accumulatorA = runningSum;
        accumulatorB = runningSum;
    }
    if (hasFirstDimension) {
        outputBuffer[outputBase + laneInSimd] = accumulatorA * inverse;
    }
    if (hasSecondDimension) {
        outputBuffer[outputBase + laneInSimd + 32u] = accumulatorB * inverse;
    }
}

/// MSL Kernel: `dsv41_vision_attention_pairfold_f32` -- the value fold, reshaped.
///
/// The ablation above puts two thirds of an attention dispatch in the fold (161 ms of
/// 196 at the largest image) and only a fifth in the dot product, so the fold is where
/// a shape change has to land. Two things about it are wrong, and this kernel changes
/// both so they can be measured apart:
///
///   * **The dimensions a lane owns are 128 bytes apart.** A lane owns `laneInSimd` and
///     `laneInSimd + 32`, so it reads two scalars from two different halves of the row
///     and issues two loads per key. Owning `2 * laneInSimd` and `2 * laneInSimd + 1`
///     instead makes the pair one aligned `float2`, which halves the fold's load count
///     for the same 64 dimensions. `headDim` is validated even, so the pair is always
///     whole.
///   * **Every key adds into the same two accumulators.** That is a 32-long dependent
///     FMA chain per tile, the same defect `#17` took 2.74x off a text key dot product
///     with by splitting the reduction. The tile's additions therefore split across four
///     accumulator pairs that are summed once at the end. The first version of this
///     kernel made that split a runtime `foldUnroll` branch and measured 1.02x, which
///     measured nothing but a branch: the fold here is unconditionally four-way, with no
///     data-dependent exit from the body, so the loads can be hoisted.
///
/// Summation order therefore differs from the shipped kernel, so this one is held to
/// the host rule (5e-4 relative) rather than to bit equality with it.
kernel void dsv41_vision_attention_pairfold_f32(
    device const float* queryPlane [[buffer(0)]],
    device const float* keyPlane [[buffer(1)]],
    device const float* valuePlane [[buffer(2)]],
    device float* outputBuffer [[buffer(3)]],
    constant uint32_t& tokens [[buffer(4)]],
    constant uint32_t& heads [[buffer(5)]],
    constant uint32_t& headDim [[buffer(6)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    uint32_t simdCount = laneCount / 32u;
    if (simdCount == 0u || simdCount > DSV41_VISION_QUERIES_PER_GROUP) return;
    if (headDim == 0u || headDim > DSV41_VISION_HEAD_DIM_MAX) return;
    uint32_t queryBlocks = (tokens + simdCount - 1u) / simdCount;
    if (groupIdx >= heads * queryBlocks) return;

    uint32_t headIdx = groupIdx / queryBlocks;
    uint32_t blockIdx = groupIdx - headIdx * queryBlocks;
    uint32_t queryIdx = blockIdx * simdCount + simdIdx;
    if (queryIdx >= tokens) return;

    float invSqrt = rsqrt((float)headDim);
    // One aligned pair of dimensions per lane: `2 * lane` and `2 * lane + 1`.
    uint32_t firstDimension = 2u * laneInSimd;
    bool ownsPair = firstDimension + 1u < headDim;
    uint64_t headBase = (uint64_t)headIdx * tokens * headDim;
    device const float* queryHead = queryPlane + headBase + (uint64_t)queryIdx * headDim;

    float runningMax = -1.0e30f;
    float runningSum = 0.0f;
    float accumulatorA0 = 0.0f;
    float accumulatorA1 = 0.0f;
    float accumulatorA2 = 0.0f;
    float accumulatorA3 = 0.0f;
    float accumulatorB0 = 0.0f;
    float accumulatorB1 = 0.0f;
    float accumulatorB2 = 0.0f;
    float accumulatorB3 = 0.0f;
    for (uint32_t tileBase = 0; tileBase < tokens; tileBase += 32u) {
        uint32_t keyIdx = tileBase + laneInSimd;
        bool inRange = keyIdx < tokens;
        float score = -1.0e30f;
        if (inRange) {
            device const float* keyRow = keyPlane + headBase + (uint64_t)keyIdx * headDim;
            float d0 = 0.0f;
            float d1 = 0.0f;
            float d2 = 0.0f;
            float d3 = 0.0f;
            uint32_t dim = 0u;
            for (; dim + 3u < headDim; dim += 4u) {
                d0 += queryHead[dim] * keyRow[dim];
                d1 += queryHead[dim + 1u] * keyRow[dim + 1u];
                d2 += queryHead[dim + 2u] * keyRow[dim + 2u];
                d3 += queryHead[dim + 3u] * keyRow[dim + 3u];
            }
            for (; dim < headDim; ++dim) {
                d0 += queryHead[dim] * keyRow[dim];
            }
            score = ((d0 + d1) + (d2 + d3)) * invSqrt;
        }

        float tileMax = simd_max(score);
        float newMax = max(runningMax, tileMax);
        float correction = exp(runningMax - newMax);
        runningSum *= correction;
        accumulatorA0 *= correction;
        accumulatorA1 *= correction;
        accumulatorA2 *= correction;
        accumulatorA3 *= correction;
        accumulatorB0 *= correction;
        accumulatorB1 *= correction;
        accumulatorB2 *= correction;
        accumulatorB3 *= correction;
        float weight = inRange ? exp(score - newMax) : 0.0f;
        runningSum += simd_sum(weight);

        // The weight broadcast is executed by EVERY lane of the group and only the
        // accumulation is guarded. `simd_shuffle` is a group collective: run by a subset
        // of a group -- which a narrow head does, because most lanes own no pair -- it
        // hands the participating lanes another lane's weight, and the only symptom is a
        // row that is 0.6 off on a narrow head while full width is exact.
        uint32_t tileKeys = tokens - tileBase;
        if (tileKeys > 32u) tileKeys = 32u;
        uint32_t index = 0u;
        for (; index + 3u < tileKeys; index += 4u) {
            float w0 = simd_shuffle(weight, (ushort)(index + 0u));
            float w1 = simd_shuffle(weight, (ushort)(index + 1u));
            float w2 = simd_shuffle(weight, (ushort)(index + 2u));
            float w3 = simd_shuffle(weight, (ushort)(index + 3u));
            if (ownsPair) {
                uint32_t key = tileBase + index;
                device const float2* row0 = (device const float2*)(valuePlane
                    + headBase + (uint64_t)(key + 0u) * headDim + firstDimension);
                device const float2* row1 = (device const float2*)(valuePlane
                    + headBase + (uint64_t)(key + 1u) * headDim + firstDimension);
                device const float2* row2 = (device const float2*)(valuePlane
                    + headBase + (uint64_t)(key + 2u) * headDim + firstDimension);
                device const float2* row3 = (device const float2*)(valuePlane
                    + headBase + (uint64_t)(key + 3u) * headDim + firstDimension);
                float2 v0 = *row0;
                float2 v1 = *row1;
                float2 v2 = *row2;
                float2 v3 = *row3;
                accumulatorA0 += w0 * v0.x;
                accumulatorB0 += w0 * v0.y;
                accumulatorA1 += w1 * v1.x;
                accumulatorB1 += w1 * v1.y;
                accumulatorA2 += w2 * v2.x;
                accumulatorB2 += w2 * v2.y;
                accumulatorA3 += w3 * v3.x;
                accumulatorB3 += w3 * v3.y;
            }
        }
        for (; index < tileKeys; ++index) {
            float tileWeight = simd_shuffle(weight, (ushort)index);
            if (ownsPair) {
                uint32_t key = tileBase + index;
                device const float2* row = (device const float2*)(valuePlane
                    + headBase + (uint64_t)key * headDim + firstDimension);
                float2 value = *row;
                accumulatorA0 += tileWeight * value.x;
                accumulatorB0 += tileWeight * value.y;
            }
        }
        runningMax = newMax;
    }

    float inverse = runningSum > 0.0f ? 1.0f / runningSum : 0.0f;
    if (ownsPair) {
        uint64_t outputBase = ((uint64_t)queryIdx * heads + headIdx) * headDim;
        outputBuffer[outputBase + firstDimension] =
            ((accumulatorA0 + accumulatorA1) + (accumulatorA2 + accumulatorA3)) * inverse;
        outputBuffer[outputBase + firstDimension + 1u] =
            ((accumulatorB0 + accumulatorB1) + (accumulatorB2 + accumulatorB3)) * inverse;
    }
}

// MARK: - DeepSeek-V4.1 vision tower: what this GPU's SIMT FP32 rate actually is

/// MSL Kernel: `dsv41_vision_fma_peak_f32` -- eight independent FMA chains per thread
/// and nothing else, i.e. the fastest a SIMT FP32 kernel can go on this machine.
///
/// "DSV4.1 #44" tried four shapes of the attention dispatch -- the shipped one at four,
/// eight and sixteen queries per threadgroup, a staged key tile, and a fold that owns an
/// aligned `float2` pair across four accumulators -- and they all landed between 0.98x
/// and 1.05x of the shipped kernel at the largest image. That is what a kernel at the
/// processor's FP32 rate looks like, but "we are at the ceiling" is only worth writing
/// down if the ceiling has been measured, so this is the measurement: the dispatch's
/// own TFLOP/s against a loop that does nothing but multiply and add. Eight chains
/// rather than one, because a single chain would measure FMA latency.
kernel void dsv41_vision_fma_peak_f32(
    device float* out [[buffer(0)]],
    constant uint32_t& iterations [[buffer(1)]],
    uint id [[thread_position_in_grid]]
) {
    float scale = 1.0f + (float)(id & 255u) * 1.0e-7f;
    float a0 = scale;
    float a1 = scale * 1.1f;
    float a2 = scale * 1.2f;
    float a3 = scale * 1.3f;
    float a4 = scale * 1.4f;
    float a5 = scale * 1.5f;
    float a6 = scale * 1.6f;
    float a7 = scale * 1.7f;
    for (uint32_t step = 0u; step < iterations; ++step) {
        a0 = fma(a0, scale, 0.5f);
        a1 = fma(a1, scale, 0.5f);
        a2 = fma(a2, scale, 0.5f);
        a3 = fma(a3, scale, 0.5f);
        a4 = fma(a4, scale, 0.5f);
        a5 = fma(a5, scale, 0.5f);
        a6 = fma(a6, scale, 0.5f);
        a7 = fma(a7, scale, 0.5f);
    }
    out[id] = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
}

// MARK: - DeepSeek-V4.1 vision tower: what this GPU's FP32 matrix units reach

/// MSL Kernel: `dsv41_vision_mma_peak_f32` -- eight independent
/// `simdgroup_multiply_accumulate` chains per SIMD group and nothing else, i.e. the
/// fastest a matrix-multiply kernel can go on this machine.
///
/// This is the probe `dsv41_vision_fma_peak_f32` cannot answer. "DSV4.1 #44" measured
/// the SIMT FP32 rate at 15.2-15.7 TFLOP/s and the attention at 1.56, i.e. 10% of it,
/// and the journal's next lever is the matrix units: one `simdgroup_float8x8` product
/// is 512 multiply-adds in a single instruction, where the shipped fold issues a
/// shuffle, an address computation and a load per two. What that is worth depends
/// entirely on whether Apple's FP32 matrix units run FASTER than the FP32 FMA pipes,
/// which is a property of the part and not something to assume.
///
/// `mode` 0 is the product alone. `mode` 1 loads the right operand from threadgroup
/// memory every step, which is what a real attention tile costs, so the difference
/// between the two modes is the price of feeding the units rather than running them.
kernel void dsv41_vision_mma_peak_f32(
    device float* out [[buffer(0)]],
    constant uint32_t& iterations [[buffer(1)]],
    constant uint32_t& mode [[buffer(2)]],
    threadgroup float* staged [[threadgroup(0)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    // One 8x8 tile shared by every group in the threadgroup, seeded from the lane so
    // the compiler cannot fold the loop into a constant.
    staged[lane] = 1.0f - (float)(lane & 31u) * 1.0e-6f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 left(1.0f + (float)(lane & 255u) * 1.0e-7f);
    simdgroup_float8x8 right(1.0f - (float)(lane & 31u) * 1.0e-6f);
    simdgroup_float8x8 accumulators[8];
    for (uint index = 0u; index < 8u; ++index) {
        accumulators[index] = simdgroup_float8x8(0.0f);
    }

    for (uint32_t step = 0u; step < iterations; ++step) {
        if (mode == 1u) {
            simdgroup_load(right, staged, 8);
        }
        // Eight chains rather than one, because a single chain would measure the
        // product's latency instead of its throughput, exactly as the FMA probe does.
        for (uint index = 0u; index < 8u; ++index) {
            simdgroup_multiply_accumulate(
                accumulators[index], left, right, accumulators[index]
            );
        }
    }

    uint32_t simdCount = laneCount / 32u;
    uint64_t base = ((uint64_t)groupIdx * simdCount + simdIdx) * 512u;
    for (uint index = 0u; index < 8u; ++index) {
        simdgroup_store(accumulators[index], out + base + index * 64u, 8);
    }
}

// MARK: - DeepSeek-V4.1 vision tower: the attention on the matrix units

/// MSL Kernel: `dsv41_vision_attention_mma_f32` -- the tower's attention as
/// `simdgroup_float8x8` products instead of per-element work.
///
/// The probe above settles what the matrix units are worth: 7.4-7.8 TFLOP/s, i.e. the
/// same rate as the FP32 FMA pipes. That is still a reason to try, because the shipped
/// kernel runs at 1.56 TFLOP/s -- 10% of the FMA peak -- and what it spends the other
/// 90% on is everything an MMA deletes. The fold issues a `simd_shuffle`, a 64-bit
/// address computation and a load per TWO multiply-adds; one `simdgroup_float8x8`
/// product is 512 of them in one instruction, read out of registers.
///
/// Two passes over the keys, which is the price of not being able to rescale a
/// fragment: `simdgroup_float8x8` is opaque, so the flash-attention rescale (`acc *=
/// exp(old - new)` when a tile raises the row maximum) cannot touch an accumulator in
/// registers. Pass one computes the row maximum and the exponentials' sum -- the score
/// products alone; pass two recomputes the scores, turns them into weights and folds
/// them into the values. That is 24 products per tile where 16 suffice.
///
/// `mode` is the read knob, because there are two ways to feed a fragment and only one
/// of them is obvious. Mode 0 stages a key or value tile in threadgroup memory first
/// and shares it between the threadgroup's SIMD groups; mode 1 points `simdgroup_load`
/// straight at the plane, which is fewer bytes moved (the staged path reads device,
/// writes threadgroup and reads threadgroup again) but stages nothing for the next
/// group to reuse. Mode 1 is only safe because the host pads every plane by a tile, so
/// the last tile's fragment load stays inside its buffer.
///
/// `simdgroup_load`'s transpose flag is what makes the score product work: the key tile
/// is `[key][dim]`, and the 8x8 the accumulator wants is `[dim][key]`.
#define DSV41_VISION_MMA_GROUPS_MAX 8u
#define DSV41_VISION_MMA_SCRATCH 136u

kernel void dsv41_vision_attention_mma_f32(
    device const float* queryPlane [[buffer(0)]],     // [heads, tokens + tile, headDim]
    device const float* keyPlane [[buffer(1)]],
    device const float* valuePlane [[buffer(2)]],
    device float* outputBuffer [[buffer(3)]],         // [tokens, heads, headDim]
    constant uint32_t& tokens [[buffer(4)]],
    constant uint32_t& heads [[buffer(5)]],
    constant uint32_t& headDim [[buffer(6)]],
    constant uint32_t& tileStride [[buffer(7)]],      // stage stride: headDim or headDim + 1
    constant uint32_t& mode [[buffer(8)]],            // 0 staged, 1 straight from the planes
    threadgroup float* queryTile [[threadgroup(0)]],  // [groups][8][tileStride]
    threadgroup float* keyTile [[threadgroup(1)]],    // [8][tileStride]
    threadgroup float* valueTile [[threadgroup(2)]],  // [8][tileStride]
    threadgroup float* scratch [[threadgroup(3)]],    // [groups]: scores 64, weights 64, scale 8
    uint groupIdx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    // The score tile is one fragment, so the head must divide into 8-wide chunks.
    if (headDim == 0u || headDim > DSV41_VISION_HEAD_DIM_MAX || (headDim & 7u) != 0u) return;
    uint32_t groupCount = laneCount / 32u;
    if (groupCount == 0u || groupCount > DSV41_VISION_MMA_GROUPS_MAX) return;
    bool staged = mode == 0u;
    uint32_t queriesPerThreadgroup = 8u * groupCount;
    uint32_t queryBlocks = (tokens + queriesPerThreadgroup - 1u) / queriesPerThreadgroup;
    if (queryBlocks == 0u || groupIdx >= heads * queryBlocks) return;

    uint32_t headIdx = groupIdx / queryBlocks;
    uint32_t queryBase =
        (groupIdx - headIdx * queryBlocks) * queriesPerThreadgroup + simdIdx * 8u;
    uint32_t chunks = headDim / 8u;
    uint32_t tileCount = 8u * headDim;

    threadgroup float* groupQuery = queryTile + (uint64_t)simdIdx * 8u * tileStride;
    threadgroup float* groupScores = scratch + (uint64_t)simdIdx * DSV41_VISION_MMA_SCRATCH;
    threadgroup float* groupWeights = groupScores + 64u;
    threadgroup float* groupScale = groupScores + 128u;

    // Every plane is otherwise `[heads, tokens, headDim]`, and the host gives the whole
    // buffer one extra tile of zeroed tail, so a fragment load over the last partial
    // tile reads either the next head's rows (finite, and dropped by the softmax) or
    // that tail rather than running past the allocation.
    uint64_t headBase = (uint64_t)headIdx * tokens * headDim;
    device const float* queryHead = queryPlane + headBase;
    device const float* keyHead = keyPlane + headBase;
    device const float* valueHead = valuePlane + headBase;

    // The query rows are staged once per threadgroup no matter which read mode the key
    // tiles take: a fragment load eight rows past the last token would read whatever
    // follows the plane, and a zero here is also what makes the width check unnecessary.
    for (uint32_t index = laneInSimd; index < tileCount; index += 32u) {
        uint32_t row = index / headDim;
        uint32_t dim = index - row * headDim;
        uint32_t token = queryBase + row;
        groupQuery[row * tileStride + dim] =
            token < tokens ? queryHead[(uint64_t)token * headDim + dim] : 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 queryFragment[8];
    for (uint32_t chunk = 0u; chunk < chunks; ++chunk) {
        simdgroup_load(queryFragment[chunk], groupQuery + chunk * 8u, tileStride);
    }

    float invSqrt = rsqrt((float)headDim);
    float rowMax = -1.0e30f;
    float rowSum = 0.0f;

    // Pass one: the row maximum and the exponentials' sum, so pass two can turn a score
    // into a weight without ever rescaling an accumulator it cannot index.
    for (uint32_t keyBase = 0u; keyBase < tokens; keyBase += 8u) {
        if (staged) {
            for (uint32_t index = lane; index < tileCount; index += laneCount) {
                uint32_t row = index / headDim;
                uint32_t dim = index - row * headDim;
                uint32_t token = keyBase + row;
                keyTile[row * tileStride + dim] =
                    token < tokens ? keyHead[(uint64_t)token * headDim + dim] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_float8x8 scores(0.0f);
        for (uint32_t chunk = 0u; chunk < chunks; ++chunk) {
            simdgroup_float8x8 keyFragment;
            if (staged) {
                simdgroup_load(keyFragment, keyTile + chunk * 8u, tileStride, ulong2(0, 0), true);
            } else {
                simdgroup_load(
                    keyFragment,
                    keyHead + (uint64_t)keyBase * headDim + chunk * 8u,
                    headDim, ulong2(0, 0), true
                );
            }
            simdgroup_multiply_accumulate(scores, queryFragment[chunk], keyFragment, scores);
        }
        simdgroup_store(scores, groupScores, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Lanes 0-7 own one query row each and carry its running maximum and sum in
        // their own registers across the whole pass.
        if (laneInSimd < 8u) {
            float tileMaximum = -1.0e30f;
            for (uint32_t key = 0u; key < 8u; ++key) {
                float scaled = groupScores[laneInSimd * 8u + key] * invSqrt;
                tileMaximum = max(tileMaximum, keyBase + key < tokens ? scaled : -1.0e30f);
            }
            float newMaximum = max(rowMax, tileMaximum);
            rowSum *= exp(rowMax - newMaximum);
            for (uint32_t key = 0u; key < 8u; ++key) {
                if (keyBase + key < tokens) {
                    rowSum += exp(groupScores[laneInSimd * 8u + key] * invSqrt - newMaximum);
                }
            }
            rowMax = newMaximum;
        }
        if (staged) {
            // Before the next step overwrites the tile this one still reads.
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Pass two: recompute the scores, normalise them against the finished row maximum,
    // and fold them into the value tile.
    simdgroup_float8x8 outputFragment[8];
    for (uint32_t chunk = 0u; chunk < chunks; ++chunk) {
        outputFragment[chunk] = simdgroup_float8x8(0.0f);
    }
    for (uint32_t keyBase = 0u; keyBase < tokens; keyBase += 8u) {
        if (staged) {
            for (uint32_t index = lane; index < tileCount; index += laneCount) {
                uint32_t row = index / headDim;
                uint32_t dim = index - row * headDim;
                uint32_t token = keyBase + row;
                bool inRange = token < tokens;
                keyTile[row * tileStride + dim] =
                    inRange ? keyHead[(uint64_t)token * headDim + dim] : 0.0f;
                valueTile[row * tileStride + dim] =
                    inRange ? valueHead[(uint64_t)token * headDim + dim] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_float8x8 scores(0.0f);
        for (uint32_t chunk = 0u; chunk < chunks; ++chunk) {
            simdgroup_float8x8 keyFragment;
            if (staged) {
                simdgroup_load(keyFragment, keyTile + chunk * 8u, tileStride, ulong2(0, 0), true);
            } else {
                simdgroup_load(
                    keyFragment,
                    keyHead + (uint64_t)keyBase * headDim + chunk * 8u,
                    headDim, ulong2(0, 0), true
                );
            }
            simdgroup_multiply_accumulate(scores, queryFragment[chunk], keyFragment, scores);
        }
        simdgroup_store(scores, groupScores, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (laneInSimd < 8u) {
            for (uint32_t key = 0u; key < 8u; ++key) {
                bool inRange = keyBase + key < tokens;
                float scaled = groupScores[laneInSimd * 8u + key] * invSqrt;
                groupWeights[laneInSimd * 8u + key] = inRange ? exp(scaled - rowMax) : 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 probabilities;
        simdgroup_load(probabilities, groupWeights, 8);
        for (uint32_t chunk = 0u; chunk < chunks; ++chunk) {
            simdgroup_float8x8 valueFragment;
            if (staged) {
                simdgroup_load(valueFragment, valueTile + chunk * 8u, tileStride);
            } else {
                simdgroup_load(
                    valueFragment, valueHead + (uint64_t)keyBase * headDim + chunk * 8u, headDim
                );
            }
            simdgroup_multiply_accumulate(
                outputFragment[chunk], probabilities, valueFragment, outputFragment[chunk]
            );
        }
        if (staged) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // One over the denominator per row, then the fragments land in the staged query
    // tile -- free by now, because the query is needed as fragments from here on.
    if (laneInSimd < 8u) {
        groupScale[laneInSimd] = rowSum > 0.0f ? 1.0f / rowSum : 0.0f;
    }
    for (uint32_t chunk = 0u; chunk < chunks; ++chunk) {
        simdgroup_store(outputFragment[chunk], groupQuery + chunk * 8u, tileStride);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint64_t outputStride = (uint64_t)heads * headDim;
    for (uint32_t index = laneInSimd; index < tileCount; index += 32u) {
        uint32_t row = index / headDim;
        uint32_t dim = index - row * headDim;
        uint32_t token = queryBase + row;
        if (token < tokens) {
            outputBuffer[(uint64_t)token * outputStride + headIdx * headDim + dim] =
                groupQuery[row * tileStride + dim] * groupScale[row];
        }
    }
}

// MARK: - DeepSeek-V4.1 vision tower: the block GEMM

/// MSL Kernel: `dsv41_vision_gemm_f32` -- the vision tower's projection,
/// `C = A * Bᵀ + bias`, over a whole block of patch tokens.
///
/// `A` is `[rows][depth]` row-major (the token matrix), `B` is `[outputs][depth]`
/// row-major, which is exactly how a `Linear`'s weight is stored, so neither operand
/// is transposed on the host; `C` is `[rows][outputs]`, the layout the host tower's
/// `linearBatched` returns. The host path already runs one Accelerate `sgemm` per
/// projection rather than a dot product per output row, so this kernel has to beat a
/// near-peak CPU GEMM to be worth anything: it exists because the largest image the
/// checkpoint accepts spends ~9.74 s of its 41.71 s in exactly these projections
/// ("DSV4.1 #37", per-token term), and because a device tower cannot hand its token
/// matrix back to the host between blocks.
///
/// One threadgroup owns a 64x64 tile of the output. Its 256 threads are eight SIMD
/// groups laid out 2x4, and each group owns 32 rows by 16 columns of that tile, i.e.
/// eight `simdgroup_float8x8` accumulators. A 64x16 chunk of each operand is staged
/// in threadgroup memory once per depth step and read by all eight groups, so the
/// weight tile is fetched once per output tile instead of once per group.
///
/// Bounds are handled by zero-filling the staged tiles and guarding only the write,
/// which is what lets a ragged `rows`, `outputs` or `depth` take the same path: a
/// zero outside the matrix contributes nothing to a dot product.
///
/// The three tiles are BOUND threadgroup buffers rather than declared arrays, and
/// that is not stylistic. Declared here, the offline `metal` compiler allocates
/// 49,152 bytes for a kernel that names 24,576 -- it duplicates the whole set, which
/// the driver tolerates and `MTL_DEBUG_LAYER` rejects against the device's 32,768
/// limit. Bound memory is sized by the host, so the number in the shader is the
/// number the device sees.
#define DSV41_VISION_GEMM_ROWS 64u
#define DSV41_VISION_GEMM_COLUMNS 64u
#define DSV41_VISION_GEMM_DEPTH 16u
#define DSV41_VISION_GEMM_THREADS 256u
#define DSV41_VISION_GEMM_GROUP_ROWS 32u
#define DSV41_VISION_GEMM_GROUP_COLUMNS 16u

kernel void dsv41_vision_gemm_f32(
    device const float* inputs [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& outputs [[buffer(5)]],
    constant uint& depth [[buffer(6)]],
    threadgroup float* inputTile [[threadgroup(0)]],
    threadgroup float* weightTile [[threadgroup(1)]],
    threadgroup float* outputTile [[threadgroup(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint simdGroup [[simdgroup_index_in_threadgroup]]
) {

    uint rowBase = group.y * DSV41_VISION_GEMM_ROWS;
    uint columnBase = group.x * DSV41_VISION_GEMM_COLUMNS;

    uint groupRow = simdGroup / 4u;
    uint groupColumn = simdGroup % 4u;
    uint fragmentRow = groupRow * DSV41_VISION_GEMM_GROUP_ROWS;
    uint fragmentColumn = groupColumn * DSV41_VISION_GEMM_GROUP_COLUMNS;

    simdgroup_float8x8 accumulator[4][2];
    for (uint r = 0u; r < 4u; ++r) {
        for (uint c = 0u; c < 2u; ++c) {
            accumulator[r][c] = simdgroup_float8x8(0.0f);
        }
    }

    // Four floats per thread fill either 64x16 tile: 1024 values, 256 threads, and
    // a thread's four are always inside one row because the tile is 16 wide.
    uint tileOffset = lane * 4u;
    uint tileRow = tileOffset / DSV41_VISION_GEMM_DEPTH;
    uint tileColumn = tileOffset % DSV41_VISION_GEMM_DEPTH;

    for (uint start = 0u; start < depth; start += DSV41_VISION_GEMM_DEPTH) {
        uint inputRow = rowBase + tileRow;
        uint weightRow = columnBase + tileRow;
        uint inputBase = inputRow * depth + start + tileColumn;
        uint weightBase = weightRow * depth + start + tileColumn;
        float4 stagedInput = float4(0.0f);
        float4 stagedWeight = float4(0.0f);
        // The row stride is a runtime value, so even `start + tileColumn` is only a
        // 4-byte-aligned offset; scalar loads are what make that safe.
        if (inputRow < rows) {
            for (uint element = 0u; element < 4u; ++element) {
                if (start + tileColumn + element < depth) {
                    stagedInput[element] = inputs[inputBase + element];
                }
            }
        }
        if (weightRow < outputs) {
            for (uint element = 0u; element < 4u; ++element) {
                if (start + tileColumn + element < depth) {
                    stagedWeight[element] = weights[weightBase + element];
                }
            }
        }
        inputTile[tileOffset + 0u] = stagedInput.x;
        inputTile[tileOffset + 1u] = stagedInput.y;
        inputTile[tileOffset + 2u] = stagedInput.z;
        inputTile[tileOffset + 3u] = stagedInput.w;
        weightTile[tileOffset + 0u] = stagedWeight.x;
        weightTile[tileOffset + 1u] = stagedWeight.y;
        weightTile[tileOffset + 2u] = stagedWeight.z;
        weightTile[tileOffset + 3u] = stagedWeight.w;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint inner = 0u; inner < DSV41_VISION_GEMM_DEPTH; inner += 8u) {
            // One input fragment serves both column fragments, so each staged row
            // is loaded once per group per depth step.
            simdgroup_float8x8 inputFragment[4];
            for (uint r = 0u; r < 4u; ++r) {
                simdgroup_load(
                    inputFragment[r],
                    inputTile + (fragmentRow + r * 8u) * DSV41_VISION_GEMM_DEPTH + inner,
                    DSV41_VISION_GEMM_DEPTH
                );
            }
            for (uint c = 0u; c < 2u; ++c) {
                // The weight tile is `[output][depth]`, so the 8x8 the accumulator
                // needs is its transpose: `simdgroup_load`'s transpose flag reads
                // the staged rows as columns.
                simdgroup_float8x8 weightFragment;
                simdgroup_load(
                    weightFragment,
                    weightTile + (fragmentColumn + c * 8u) * DSV41_VISION_GEMM_DEPTH + inner,
                    DSV41_VISION_GEMM_DEPTH,
                    ulong2(0, 0),
                    true
                );
                for (uint r = 0u; r < 4u; ++r) {
                    simdgroup_multiply_accumulate(
                        accumulator[r][c], inputFragment[r], weightFragment, accumulator[r][c]
                    );
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < 4u; ++r) {
        for (uint c = 0u; c < 2u; ++c) {
            simdgroup_store(
                accumulator[r][c],
                outputTile + (fragmentRow + r * 8u) * DSV41_VISION_GEMM_COLUMNS
                    + fragmentColumn + c * 8u,
                DSV41_VISION_GEMM_COLUMNS
            );
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Four float4-sized writes per thread cover the 4096-value output tile.
    for (uint pass = 0u; pass < 4u; ++pass) {
        uint offset = pass * DSV41_VISION_GEMM_THREADS * 4u + lane * 4u;
        uint localRow = offset / DSV41_VISION_GEMM_COLUMNS;
        uint outputRow = rowBase + localRow;
        if (outputRow >= rows) continue;
        uint localColumn = offset % DSV41_VISION_GEMM_COLUMNS;
        for (uint element = 0u; element < 4u; ++element) {
            uint column = columnBase + localColumn + element;
            if (column >= outputs) break;
            output[outputRow * outputs + column] = outputTile[offset + element] + bias[column];
        }
    }
}

/// MSL Kernel: `dsv41_vision_gelu_f32` -- the aligner's activation.
///
/// The checkpoint's `F.gelu` is the exact erf form, not the tanh approximation, so
/// the rule is `0.5 * x * (1 + erf(x / sqrt(2)))`. MSL has no `erf`, so the kernel
/// carries Abramowitz & Stegun 7.1.26 (`|error| <= 1.5e-7`), which is far below the
/// parity bar the tower's aligner is held to. In-place is safe (a thread reads and
/// writes one index) and is what lets the aligner's first projection's output be
/// its own input.
inline float dsv41_erf_approximation(float value) {
    float sign = value < 0.0f ? -1.0f : 1.0f;
    float magnitude = fabs(value);
    float t = 1.0f / (1.0f + 0.3275911f * magnitude);
    float polynomial = t * (
        0.254829592f + t * (
            -0.284496736f + t * (
                1.421413741f + t * (
                    -1.453152027f + t * 1.061405429f
                )
            )
        )
    );
    return sign * (1.0f - polynomial * exp(-magnitude * magnitude));
}

kernel void dsv41_vision_gelu_f32(
    device const float* inVector [[buffer(0)]],
    device float* outVector [[buffer(1)]],
    constant uint32_t& count [[buffer(2)]],
    uint index [[thread_position_in_grid]]
) {
    if (index >= count) return;
    float value = inVector[index];
    outVector[index] = 0.5f * value
        * (1.0f + dsv41_erf_approximation(value * 0.70710678118654752440f));
}

/// MSL Kernel: `dsv41_vision_silu_mul_f32` -- the tower's gated MLP activation.
///
/// `w1` emits the gate half followed by the up half of one row, and the block's
/// rule is `silu(gate) * up`. One thread owns one output unit of one token, so a
/// token's gate and up halves are read from the same row and no staging is needed.
kernel void dsv41_vision_silu_mul_f32(
    device const float* gateAndUp [[buffer(0)]],   // [tokens, 2 * intermediate]
    device float* outVector [[buffer(1)]],         // [tokens, intermediate]
    constant uint32_t& intermediate [[buffer(2)]],
    uint2 position [[thread_position_in_grid]]
) {
    uint unit = position.x;
    uint token = position.y;
    if (intermediate == 0u || unit >= intermediate) return;
    uint64_t base = (uint64_t)token * (uint64_t)(2u * intermediate);
    float gate = gateAndUp[base + unit];
    float up = gateAndUp[base + (uint64_t)intermediate + unit];
    float silu = gate / (1.0f + exp(-gate));
    outVector[(uint64_t)token * intermediate + unit] = silu * up;
}

/// MSL Kernel: `dsv41_vision_unshuffle_f32` -- the aligner's pixel-unshuffle.
///
/// `F.unfold` after `F.pad(x, (0, -n_w % r, 0, -n_h % r))`: a cell is channel-major,
/// and inside a channel the `ratio x ratio` block is row-major. The padded cells
/// read outside the patch grid, so those slots are written as zero rather than
/// left uninitialized. One thread owns one value of one cell.
kernel void dsv41_vision_unshuffle_f32(
    device const float* patches [[buffer(0)]],   // [patchRows * patchColumns, width]
    device float* cells [[buffer(1)]],           // [cells, width * ratio * ratio]
    constant uint32_t& patchRows [[buffer(2)]],
    constant uint32_t& patchColumns [[buffer(3)]],
    constant uint32_t& width [[buffer(4)]],
    constant uint32_t& ratio [[buffer(5)]],
    uint2 position [[thread_position_in_grid]]
) {
    if (ratio == 0u || width == 0u) return;
    uint cellVolume = width * ratio * ratio;
    uint element = position.x;
    uint cellIndex = position.y;
    if (element >= cellVolume) return;
    uint gridColumns = (patchColumns + ratio - 1u) / ratio;
    uint gridRows = (patchRows + ratio - 1u) / ratio;
    if (cellIndex >= gridRows * gridColumns) return;

    uint cellRow = cellIndex / gridColumns;
    uint cellColumn = cellIndex - cellRow * gridColumns;
    uint innerRow = (element / ratio) % ratio;
    uint innerColumn = element % ratio;
    uint channel = element / (ratio * ratio);
    uint sourceRow = cellRow * ratio + innerRow;
    uint sourceColumn = cellColumn * ratio + innerColumn;

    float value = 0.0f;
    if (sourceRow < patchRows && sourceColumn < patchColumns) {
        value = patches[((uint64_t)sourceRow * patchColumns + sourceColumn) * width + channel];
    }
    cells[(uint64_t)cellIndex * cellVolume + element] = value;
}

// ============================================================================
// MARK: - Standard GQA decode: flash-decoding split-K
//
// `gqa_attention_decode_standard_f16` / `_fp8` run the WHOLE layer's attention
// in ONE threadgroup (grid `(numQHeads, 1)`, i.e. 56 threads for Nanbeige) and
// each thread walks the entire KV serially — at 3k positions that is ~9M
// head-key iterations per token on a single GPU core. These chunked twins keep
// the arithmetic identical (same online-softmax rule, same FP8 per-position
// scales) but give every (head, KV chunk) its own thread, so the grid is
// `(numQHeads, numChunks)` and a following combine pass merges the partials.
// Partials use the same layout as the fused-Q+Gate chunked path, so they share
// `attnPartialM/L/Acc`: M/L are `numQHeads * numChunks` floats, Acc is
// `numQHeads * numChunks * headDim` floats, indexed `head * numChunks + chunk`.
// ============================================================================

/// Standard GQA decode, FP16 KV, split-K across KV chunks. Partial pass.
///
/// One 32-lane threadgroup per (head, chunk). Lane `l` owns four CONTIGUOUS
/// hidden dimensions (`4l .. 4l+3`), so its query and online-softmax
/// accumulator live in registers (`float4`) and each key costs one 8-byte load
/// per lane (the whole `headDim` row across the warp), one dot, one `simd_sum`
/// and two FMAs.
///
/// The previous shape kept `float4 acc[64]` indexed by a runtime loop variable,
/// which MSL places in thread-local memory: every key re-read and re-wrote 1 KB
/// of spilled registers, so the cost was linear in the walk and dominated a long
/// context (the reason decode fell to ~1.4 tok/s at 21k positions while a short
/// one ran at 11.7). `headDim == 128` is required — exactly four dimensions per
/// lane — and the host keeps the unsplit kernel otherwise.
kernel void gqa_attention_decode_standard_f16_chunked(
    device const float* qVector [[buffer(0)]],     // [numQHeads * headDim]
    device const half* kCacheBuffer [[buffer(1)]],
    device const half* vCacheBuffer [[buffer(2)]],
    device float* partialM [[buffer(3)]],
    device float* partialL [[buffer(4)]],
    device float* partialAcc [[buffer(5)]],
    constant uint32_t& seqLen [[buffer(6)]],
    constant uint32_t& numQHeads [[buffer(7)]],
    constant uint32_t& numKvHeads [[buffer(8)]],
    constant uint32_t& headDim [[buffer(9)]],
    constant uint32_t& chunkSize [[buffer(10)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint2 gridDim [[threadgroups_per_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint qHeadIdx = tgPos.x;
    uint chunkIdx = tgPos.y;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;
    uint32_t dimBase = laneId * 4;

    float4 q4 = *(device const float4*)(qVector + (qHeadIdx * headDim) + dimBase);
    float invSqrtHeadDim = rsqrt((float)headDim);

    uint32_t currentSeqLen = (seqLen == 0) ? 1 : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + 1) : seqLen);
    uint32_t chunkStart = chunkIdx * chunkSize;
    uint32_t chunkEnd = min(chunkStart + chunkSize, currentSeqLen);

    float4 acc4 = float4(0.0f);
    float m = -1e20f;
    float l = 0.0f;

    for (uint32_t tau = chunkStart; tau < chunkEnd; tau++) {
        uint32_t base = (tau * kvStride) + kvHeadBase + dimBase;
        float4 k4 = float4(*(device const half4*)(kCacheBuffer + base));
        float score = simd_sum(dot(q4, k4)) * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }
        float alpha = exp(m_prev - m);
        float beta = exp(score - m);
        l = (l * alpha) + beta;

        float4 v4 = float4(*(device const half4*)(vCacheBuffer + base));
        acc4 = (acc4 * alpha) + (beta * v4);
    }

    uint32_t partIdx = (qHeadIdx * gridDim.y) + chunkIdx;
    if (laneId == 0) {
        partialM[partIdx] = m;
        partialL[partIdx] = l;
    }
    *(device float4*)(partialAcc + ((uint64_t)partIdx * headDim) + dimBase) = acc4;
}

/// Standard GQA decode, FP8 KV, split-K across KV chunks. Partial pass.
/// Register-resident accumulator over four contiguous dims per lane, exactly as
/// the FP16 twin; the per-position K/V scales are unchanged.
kernel void gqa_attention_decode_standard_fp8_chunked(
    device const float* qVector [[buffer(0)]],     // [numQHeads * headDim]
    device const char* kCacheBuffer [[buffer(1)]],
    device const char* vCacheBuffer [[buffer(2)]],
    device const half* kScaleBuffer [[buffer(3)]],
    device const half* vScaleBuffer [[buffer(4)]],
    device float* partialM [[buffer(5)]],
    device float* partialL [[buffer(6)]],
    device float* partialAcc [[buffer(7)]],
    constant uint32_t& seqLen [[buffer(8)]],
    constant uint32_t& numQHeads [[buffer(9)]],
    constant uint32_t& numKvHeads [[buffer(10)]],
    constant uint32_t& headDim [[buffer(11)]],
    constant uint32_t& chunkSize [[buffer(12)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint2 gridDim [[threadgroups_per_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint qHeadIdx = tgPos.x;
    uint chunkIdx = tgPos.y;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;
    uint32_t dimBase = laneId * 4;

    float4 q4 = *(device const float4*)(qVector + (qHeadIdx * headDim) + dimBase);
    float invSqrtHeadDim = rsqrt((float)headDim);

    uint32_t currentSeqLen = (seqLen == 0) ? 1 : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + 1) : seqLen);
    uint32_t chunkStart = chunkIdx * chunkSize;
    uint32_t chunkEnd = min(chunkStart + chunkSize, currentSeqLen);

    float4 acc4 = float4(0.0f);
    float m = -1e20f;
    float l = 0.0f;

    for (uint32_t tau = chunkStart; tau < chunkEnd; tau++) {
        uint32_t scaleIdx = (tau * numKvHeads) + kvHeadIdx;
        float kScale = float(kScaleBuffer[scaleIdx]);
        float vScale = float(vScaleBuffer[scaleIdx]);

        uint32_t base = (tau * kvStride) + kvHeadBase + dimBase;
        char4 kc = *(device const char4*)(kCacheBuffer + base);
        float4 k4 = float4(float(kc.x), float(kc.y), float(kc.z), float(kc.w));
        float score = simd_sum(dot(q4, k4) * kScale) * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }
        float alpha = exp(m_prev - m);
        float beta = exp(score - m);
        l = (l * alpha) + beta;

        char4 vc = *(device const char4*)(vCacheBuffer + base);
        float4 v4 = float4(float(vc.x), float(vc.y), float(vc.z), float(vc.w));
        acc4 = (acc4 * alpha) + ((beta * vScale) * v4);
    }

    uint32_t partIdx = (qHeadIdx * gridDim.y) + chunkIdx;
    if (laneId == 0) {
        partialM[partIdx] = m;
        partialL[partIdx] = l;
    }
    *(device float4*)(partialAcc + ((uint64_t)partIdx * headDim) + dimBase) = acc4;
}

/// Combine pass for the standard-GQA split-K decode. One 32-lane threadgroup per
/// head, lane `l` owning the same four contiguous dims as the partial pass, so
/// the merge (running max, weighted sum, normalize) is all registers and one
/// 16-byte load per chunk per lane.
kernel void gqa_attention_decode_standard_chunked_combine(
    device const float* partialM [[buffer(0)]],
    device const float* partialL [[buffer(1)]],
    device const float* partialAcc [[buffer(2)]],
    device float* attnOutBuffer [[buffer(3)]],
    constant uint32_t& numChunks [[buffer(4)]],
    constant uint32_t& numQHeads [[buffer(5)]],
    constant uint32_t& headDim [[buffer(6)]],
    uint headPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint qHeadIdx = headPos;
    if (qHeadIdx >= numQHeads) return;

    uint32_t dimBase = laneId * 4;

    float M = -1e20f;
    for (uint32_t c = 0; c < numChunks; c++) {
        float m = partialM[(qHeadIdx * numChunks) + c];
        if (m > M) M = m;
    }

    float4 acc4 = float4(0.0f);
    float L = 0.0f;
    for (uint32_t c = 0; c < numChunks; c++) {
        uint32_t partIdx = (qHeadIdx * numChunks) + c;
        float l_c = partialL[partIdx];
        float w = (l_c > 0.0f) ? exp(partialM[partIdx] - M) : 0.0f;
        L += l_c * w;
        float4 p4 = *(device const float4*)(partialAcc + ((uint64_t)partIdx * headDim) + dimBase);
        acc4 += p4 * w;
    }

    float invL = (L > 0.0f) ? (1.0f / L) : 0.0f;
    *(device float4*)(attnOutBuffer + (qHeadIdx * headDim) + dimBase) = acc4 * invL;
}

/// Weight-stationary batched Q8 affine GEMV (out = W * x). Grid:
/// (outDim, ceil(batch / 16)) threadgroups of 32 lanes.
kernel void q8_gemv_batched(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const uchar* rawBiasBuffer [[buffer(2)]],
    device const float* inputBatched [[buffer(3)]],
    device float* outputBatched [[buffer(4)]],
    constant uint64_t& weightOffset [[buffer(5)]],
    constant uint64_t& scaleOffset [[buffer(6)]],
    constant uint64_t& biasOffset [[buffer(7)]],
    constant uint32_t& inDim [[buffer(8)]],
    constant uint32_t& outDim [[buffer(9)]],
    constant uint32_t& groupSize [[buffer(10)]],
    constant uint32_t& batch [[buffer(11)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint row = tgPos.x;
    uint t0 = tgPos.y * 16;
    if (row >= outDim || t0 >= batch) return;

    uint32_t numGroups = (groupSize > 0) ? (inDim / groupSize) : 0;
    device const uchar* wRow = rawWeightBuffer + weightOffset + ((uint64_t)row * inDim);
    device const uchar* sRow = rawScaleBuffer + scaleOffset + ((uint64_t)row * numGroups * 2);
    device const uchar* bRow = rawBiasBuffer + biasOffset + ((uint64_t)row * numGroups * 2);

    float acc[16];
    for (uint t = 0; t < 16; t++) {
        acc[t] = 0.0f;
    }

    uint32_t numChunks = inDim / 8;
    for (uint32_t c = laneId; c < numChunks; c += 32) {
        uint32_t baseCol = c * 8;
        // Clamped like `q8_gemv`'s chunk loop: a row whose width is not a
        // multiple of `groupSize` would otherwise index past the row's scale
        // companion and weight the next row's scales into this one.
        uint32_t g = min((groupSize > 0) ? (baseCol / groupSize) : 0,
                         (groupSize > 0 && inDim >= groupSize) ? (inDim / groupSize - 1) : 0);
        float scale = read_bf16_unaligned(sRow + g * 2);
        float bias = read_bf16_unaligned(bRow + g * 2);

        uchar4 w0 = *(device const uchar4*)(wRow + baseCol);
        uchar4 w1 = *(device const uchar4*)(wRow + baseCol + 4);
        float4 wA = float4(float(w0.x), float(w0.y), float(w0.z), float(w0.w));
        float4 wB = float4(float(w1.x), float(w1.y), float(w1.z), float(w1.w));

        for (uint t = 0; t < 16; t++) {
            device const float4* in4 = (device const float4*)(inputBatched + ((uint64_t)min(t0 + t, batch - 1) * inDim));
            float4 in_lo = in4[c * 2 + 0];
            float4 in_hi = in4[c * 2 + 1];
            float xsum = (in_lo.x + in_lo.y + in_lo.z + in_lo.w) + (in_hi.x + in_hi.y + in_hi.z + in_hi.w);
            acc[t] += scale * (dot(wA, in_lo) + dot(wB, in_hi)) + bias * xsum;
        }
    }

    for (uint t = 0; t < 16; t++) {
        float total = simd_sum(acc[t]);
        if (laneId == 0 && t0 + t < batch) {
            outputBatched[(uint64_t)(t0 + t) * outDim + row] = total;
        }
    }
}

/// Weight-stationary batched Q8 affine SwiGLU gate+up. Grid:
/// (intermediateDim, ceil(batch / 16)) threadgroups of 32 lanes. Writes
/// `silu(gate) * up` for every token of the block, so the caller clears nothing
/// here. Same 8-bit layout as `q8_swiglu_gate_up` (values, then the per-group
/// scale and bias companions).
kernel void q8_swiglu_gate_up_batched(
    device const uchar* rawGateWeight [[buffer(0)]],
    device const uchar* rawGateScales [[buffer(1)]],
    device const uchar* rawGateBiases [[buffer(2)]],
    device const uchar* rawUpWeight [[buffer(3)]],
    device const uchar* rawUpScales [[buffer(4)]],
    device const uchar* rawUpBiases [[buffer(5)]],
    device const float* inputBatched [[buffer(6)]],
    device float* intermediateOutput [[buffer(7)]],
    constant uint64_t& gateWeightOffset [[buffer(8)]],
    constant uint64_t& gateScaleOffset [[buffer(9)]],
    constant uint64_t& gateBiasOffset [[buffer(10)]],
    constant uint64_t& upWeightOffset [[buffer(11)]],
    constant uint64_t& upScaleOffset [[buffer(12)]],
    constant uint64_t& upBiasOffset [[buffer(13)]],
    constant uint32_t& hiddenDim [[buffer(14)]],
    constant uint32_t& intermediateDim [[buffer(15)]],
    constant uint32_t& groupSize [[buffer(16)]],
    constant uint32_t& batch [[buffer(17)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint r = tgPos.x;
    uint t0 = tgPos.y * 16;
    if (r >= intermediateDim || t0 >= batch) return;

    uint32_t numGroups = (groupSize > 0) ? (hiddenDim / groupSize) : 0;
    device const uchar* gWRow = rawGateWeight + gateWeightOffset + ((uint64_t)r * hiddenDim);
    device const uchar* gSRow = rawGateScales + gateScaleOffset + ((uint64_t)r * numGroups * 2);
    device const uchar* gBRow = rawGateBiases + gateBiasOffset + ((uint64_t)r * numGroups * 2);

    device const uchar* uWRow = rawUpWeight + upWeightOffset + ((uint64_t)r * hiddenDim);
    device const uchar* uSRow = rawUpScales + upScaleOffset + ((uint64_t)r * numGroups * 2);
    device const uchar* uBRow = rawUpBiases + upBiasOffset + ((uint64_t)r * numGroups * 2);

    float gAcc[16];
    float uAcc[16];
    for (uint t = 0; t < 16; t++) {
        gAcc[t] = 0.0f;
        uAcc[t] = 0.0f;
    }

    uint32_t numChunks = hiddenDim / 8;
    for (uint32_t c = laneId; c < numChunks; c += 32) {
        uint32_t baseCol = c * 8;
        // Clamped like `q8_gemv`'s chunk loop: a row whose width is not a
        // multiple of `groupSize` would otherwise index past the row's scale
        // companion and weight the next row's scales into this one.
        uint32_t g = min((groupSize > 0) ? (baseCol / groupSize) : 0,
                         (groupSize > 0 && hiddenDim >= groupSize) ? (hiddenDim / groupSize - 1) : 0);
        float gScale = read_bf16_unaligned(gSRow + g * 2);
        float gBias = read_bf16_unaligned(gBRow + g * 2);
        float uScale = read_bf16_unaligned(uSRow + g * 2);
        float uBias = read_bf16_unaligned(uBRow + g * 2);

        uchar4 gw0 = *(device const uchar4*)(gWRow + baseCol);
        uchar4 gw1 = *(device const uchar4*)(gWRow + baseCol + 4);
        uchar4 uw0 = *(device const uchar4*)(uWRow + baseCol);
        uchar4 uw1 = *(device const uchar4*)(uWRow + baseCol + 4);
        float4 gA = float4(float(gw0.x), float(gw0.y), float(gw0.z), float(gw0.w));
        float4 gB = float4(float(gw1.x), float(gw1.y), float(gw1.z), float(gw1.w));
        float4 uA = float4(float(uw0.x), float(uw0.y), float(uw0.z), float(uw0.w));
        float4 uB = float4(float(uw1.x), float(uw1.y), float(uw1.z), float(uw1.w));

        for (uint t = 0; t < 16; t++) {
            device const float4* in4 = (device const float4*)(inputBatched + ((uint64_t)min(t0 + t, batch - 1) * hiddenDim));
            float4 in_lo = in4[c * 2 + 0];
            float4 in_hi = in4[c * 2 + 1];
            float xsum = (in_lo.x + in_lo.y + in_lo.z + in_lo.w) + (in_hi.x + in_hi.y + in_hi.z + in_hi.w);
            gAcc[t] += gScale * (dot(gA, in_lo) + dot(gB, in_hi)) + gBias * xsum;
            uAcc[t] += uScale * (dot(uA, in_lo) + dot(uB, in_hi)) + uBias * xsum;
        }
    }

    for (uint t = 0; t < 16; t++) {
        float gv = simd_sum(gAcc[t]);
        float uv = simd_sum(uAcc[t]);
        if (laneId == 0 && t0 + t < batch) {
            float silu_gate = gv / (1.0f + exp(-gv));
            intermediateOutput[(uint64_t)(t0 + t) * intermediateDim + r] = silu_gate * uv;
        }
    }
}

/// Weight-stationary batched Q8 affine down projection, accumulating
/// `routingWeight * (W * x)` into the caller's buffer (which it must clear
/// first, exactly as the per-token form requires). Grid:
/// (hiddenDim, ceil(batch / 16)) threadgroups of 32 lanes.
kernel void q8_down_proj_accumulate_batched(
    device const uchar* rawDownWeight [[buffer(0)]],
    device const uchar* rawDownScales [[buffer(1)]],
    device const uchar* rawDownBiases [[buffer(2)]],
    device const float* intermediateBatched [[buffer(3)]],
    device float* outputAccumulator [[buffer(4)]],
    constant uint64_t& downWeightOffset [[buffer(5)]],
    constant uint64_t& downScaleOffset [[buffer(6)]],
    constant uint64_t& downBiasOffset [[buffer(7)]],
    constant uint32_t& intermediateDim [[buffer(8)]],
    constant uint32_t& hiddenDim [[buffer(9)]],
    constant uint32_t& groupSize [[buffer(10)]],
    constant float& routingWeight [[buffer(11)]],
    constant uint32_t& batch [[buffer(12)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint d = tgPos.x;
    uint t0 = tgPos.y * 16;
    if (d >= hiddenDim || t0 >= batch) return;

    uint32_t numGroups = (groupSize > 0) ? (intermediateDim / groupSize) : 0;
    device const uchar* dWRow = rawDownWeight + downWeightOffset + ((uint64_t)d * intermediateDim);
    device const uchar* dSRow = rawDownScales + downScaleOffset + ((uint64_t)d * numGroups * 2);
    device const uchar* dBRow = rawDownBiases + downBiasOffset + ((uint64_t)d * numGroups * 2);

    float acc[16];
    for (uint t = 0; t < 16; t++) {
        acc[t] = 0.0f;
    }

    uint32_t numChunks = intermediateDim / 8;
    for (uint32_t c = laneId; c < numChunks; c += 32) {
        uint32_t baseCol = c * 8;
        // Clamped like `q8_gemv`'s chunk loop: a row whose width is not a
        // multiple of `groupSize` would otherwise index past the row's scale
        // companion and weight the next row's scales into this one.
        uint32_t g = min((groupSize > 0) ? (baseCol / groupSize) : 0,
                         (groupSize > 0 && intermediateDim >= groupSize) ? (intermediateDim / groupSize - 1) : 0);
        float scale = read_bf16_unaligned(dSRow + g * 2);
        float bias = read_bf16_unaligned(dBRow + g * 2);

        uchar4 w0 = *(device const uchar4*)(dWRow + baseCol);
        uchar4 w1 = *(device const uchar4*)(dWRow + baseCol + 4);
        float4 wA = float4(float(w0.x), float(w0.y), float(w0.z), float(w0.w));
        float4 wB = float4(float(w1.x), float(w1.y), float(w1.z), float(w1.w));

        for (uint t = 0; t < 16; t++) {
            device const float4* in4 = (device const float4*)(intermediateBatched + ((uint64_t)min(t0 + t, batch - 1) * intermediateDim));
            float4 in_lo = in4[c * 2 + 0];
            float4 in_hi = in4[c * 2 + 1];
            float xsum = (in_lo.x + in_lo.y + in_lo.z + in_lo.w) + (in_hi.x + in_hi.y + in_hi.z + in_hi.w);
            acc[t] += scale * (dot(wA, in_lo) + dot(wB, in_hi)) + bias * xsum;
        }
    }

    for (uint t = 0; t < 16; t++) {
        float total = simd_sum(acc[t]);
        if (laneId == 0 && t0 + t < batch) {
            outputAccumulator[(uint64_t)(t0 + t) * hiddenDim + d] += routingWeight * total;
        }
    }
}

// MARK: - Standard GQA prefill attention, SIMD-lane tiled
//
// `gqa_attention_decode_standard_*` used for prefill gives a (head, row) pair a
// single THREAD that walks the row's whole causal range, so the head's 128-wide
// dot product is one lane's serial FMA chain. These give the pair a 32-lane
// threadgroup instead: lane `l` owns four contiguous dimensions (`4l .. 4l+3`),
// so its query and online-softmax accumulator stay in registers, each key is one
// 8-byte load per lane (the whole row across the warp) plus one `simd_sum`, and
// no threadgroup memory or barrier is involved.
//
// FIX #6a measured a ROWS-chunked prefill attention 0.2-0.3x the old kernel and
// that form stays reverted; this is the SIMD-tiling rewrite that note asked for.
// `headDim == 128` is required (four dimensions per lane); the host falls back to
// the per-thread kernel otherwise.
// ============================================================================

/// Standard GQA prefill attention, FP16 KV, SIMD-tiled. Grid:
/// (numQHeads, rows) threadgroups of 32 lanes.
kernel void gqa_attention_prefill_standard_f16(
    device const float* qVector [[buffer(0)]],     // [rows * numQHeads * headDim]
    device const half* kCacheBuffer [[buffer(1)]],
    device const half* vCacheBuffer [[buffer(2)]],
    device float* attnOutBuffer [[buffer(3)]],     // [rows * numQHeads * headDim]
    constant uint32_t& seqLen [[buffer(4)]],
    constant uint32_t& numQHeads [[buffer(5)]],
    constant uint32_t& numKvHeads [[buffer(6)]],
    constant uint32_t& headDim [[buffer(7)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint qHeadIdx = tgPos.x;
    uint rowIdx = tgPos.y;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;
    uint32_t dimBase = laneId * 4;
    uint64_t qBase = ((uint64_t)rowIdx * numQHeads + qHeadIdx) * (uint64_t)headDim;

    float4 q4 = *(device const float4*)(qVector + qBase + dimBase);
    float invSqrtHeadDim = rsqrt((float)headDim);

    uint32_t currentSeqLen = (seqLen == 0)
        ? (rowIdx + 1)
        : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + rowIdx + 1) : seqLen);

    float4 acc4 = float4(0.0f);
    float m = -1e20f;
    float l = 0.0f;

    for (uint32_t tau = 0; tau < currentSeqLen; tau++) {
        uint32_t base = (tau * kvStride) + kvHeadBase + dimBase;
        float4 k4 = float4(*(device const half4*)(kCacheBuffer + base));
        float score = simd_sum(dot(q4, k4)) * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }
        float alpha = exp(m_prev - m);
        float beta = exp(score - m);
        l = (l * alpha) + beta;

        float4 v4 = float4(*(device const half4*)(vCacheBuffer + base));
        acc4 = (acc4 * alpha) + (beta * v4);
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    *(device float4*)(attnOutBuffer + qBase + dimBase) = acc4 * invL;
}

/// Standard GQA prefill attention, FP8 KV, SIMD-tiled. Grid:
/// (numQHeads, rows) threadgroups of 32 lanes.
kernel void gqa_attention_prefill_standard_fp8(
    device const float* qVector [[buffer(0)]],     // [rows * numQHeads * headDim]
    device const char* kCacheBuffer [[buffer(1)]],
    device const char* vCacheBuffer [[buffer(2)]],
    device const half* kScaleBuffer [[buffer(3)]],
    device const half* vScaleBuffer [[buffer(4)]],
    device float* attnOutBuffer [[buffer(5)]],     // [rows * numQHeads * headDim]
    constant uint32_t& seqLen [[buffer(6)]],
    constant uint32_t& numQHeads [[buffer(7)]],
    constant uint32_t& numKvHeads [[buffer(8)]],
    constant uint32_t& headDim [[buffer(9)]],
    uint2 tgPos [[threadgroup_position_in_grid]],
    uint laneId [[thread_index_in_simdgroup]]
) {
    uint qHeadIdx = tgPos.x;
    uint rowIdx = tgPos.y;
    if (qHeadIdx >= numQHeads) return;

    uint32_t headsPerKv = numQHeads / numKvHeads;
    uint32_t kvHeadIdx = qHeadIdx / headsPerKv;
    uint32_t kvStride = numKvHeads * headDim;
    uint32_t kvHeadBase = kvHeadIdx * headDim;
    uint32_t dimBase = laneId * 4;
    uint64_t qBase = ((uint64_t)rowIdx * numQHeads + qHeadIdx) * (uint64_t)headDim;

    float4 q4 = *(device const float4*)(qVector + qBase + dimBase);
    float invSqrtHeadDim = rsqrt((float)headDim);

    uint32_t currentSeqLen = (seqLen == 0)
        ? (rowIdx + 1)
        : ((seqLen & 0x80000000) ? ((seqLen & 0x7FFFFFFF) + rowIdx + 1) : seqLen);

    float4 acc4 = float4(0.0f);
    float m = -1e20f;
    float l = 0.0f;

    for (uint32_t tau = 0; tau < currentSeqLen; tau++) {
        uint32_t scaleIdx = (tau * numKvHeads) + kvHeadIdx;
        float kScale = float(kScaleBuffer[scaleIdx]);
        float vScale = float(vScaleBuffer[scaleIdx]);

        uint32_t base = (tau * kvStride) + kvHeadBase + dimBase;
        char4 kc = *(device const char4*)(kCacheBuffer + base);
        float4 k4 = float4(float(kc.x), float(kc.y), float(kc.z), float(kc.w));
        float score = simd_sum(dot(q4, k4) * kScale) * invSqrtHeadDim;

        float m_prev = m;
        if (score > m) {
            m = score;
        }
        float alpha = exp(m_prev - m);
        float beta = exp(score - m);
        l = (l * alpha) + beta;

        char4 vc = *(device const char4*)(vCacheBuffer + base);
        float4 v4 = float4(float(vc.x), float(vc.y), float(vc.z), float(vc.w));
        acc4 = (acc4 * alpha) + ((beta * vScale) * v4);
    }

    float invL = (l > 0.0f) ? (1.0f / l) : 0.0f;
    *(device float4*)(attnOutBuffer + qBase + dimBase) = acc4 * invL;
}

// ============================================================================
// Inkling 2 Mini (inkling_* prefix)
//
// The device graph's kernels, each checked against the host reference graph
// (Inkling2Forward.swift / Inkling2Primitives.swift) rather than against a
// second GPU implementation: the host graph is what matches the checkpoint's
// own Transformers reference, so a kernel that agrees with it agrees with the
// model. Every buffer is FP32 unless its name says otherwise, which is what
// the reference keeps in FP32 (convolutions, gates, routing, residual reads).
// ============================================================================

// A weighted RMS norm: `x * rsqrt(mean(x^2) + eps) * gain`, one threadgroup per
// row, the gain read as plain floats.
kernel void inkling_rmsnorm_f32(
    device const float* inVector [[buffer(0)]],
    device const uchar* gain [[buffer(1)]],
    device float* outVector [[buffer(2)]],
    constant uint32_t& dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    // The gain's byte offset inside its shard, as a constant: a tensor offset
    // is not 256-byte aligned, so it cannot be the bind offset.
    constant uint64_t& gainOffset [[buffer(5)]],
    threadgroup float* sharedWarpSums [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint tgIdx [[threadgroup_position_in_grid]]
) {
    device const float* inRow = inVector + ((uint64_t)tgIdx * dim);
    device float* outRow = outVector + ((uint64_t)tgIdx * dim);
    device const uchar* gainRow = gain + gainOffset;
    float localSum = 0.0f;
    for (uint i = tid; i < dim; i += tgSize) {
        float v = inRow[i];
        localSum += v * v;
    }
    float totalSum = threadgroup_reduce_sum(localSum, sharedWarpSums, tid, tgSize);
    float invRms = rsqrt(totalSum / (float)dim + eps);
    for (uint i = tid; i < dim; i += tgSize) {
        outRow[i] = inRow[i] * invRms * read_bf16_unaligned(gainRow + (uint64_t)i * 2);
    }
}

// An UNWEIGHTED RMS norm, which the block read applies to every stack entry
// before scoring it.
kernel void inkling_rmsnorm_no_gain_f32(
    device const float* inVector [[buffer(0)]],
    device float* outVector [[buffer(1)]],
    constant uint32_t& dim [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    threadgroup float* sharedWarpSums [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint tgIdx [[threadgroup_position_in_grid]]
) {
    device const float* inRow = inVector + ((uint64_t)tgIdx * dim);
    device float* outRow = outVector + ((uint64_t)tgIdx * dim);
    float localSum = 0.0f;
    for (uint i = tid; i < dim; i += tgSize) {
        float v = inRow[i];
        localSum += v * v;
    }
    float totalSum = threadgroup_reduce_sum(localSum, sharedWarpSums, tid, tgSize);
    float invRms = rsqrt(totalSum / (float)dim + eps);
    for (uint i = tid; i < dim; i += tgSize) {
        outRow[i] = inRow[i] * invRms;
    }
}

// The softcapped SwiGLU: `softcap(g, gateCap) * sigmoid(g) * softcap(u, upCap)`
// with `softcap(x, c) = tanh(x / c) * c`. Note WHAT is capped and in which
// order: the gate is softcapped FIRST and then gated by the plain sigmoid, which
// is what the host oracle computes. `softcap(sigmoid(g) * g)` -- gating before
// the cap -- is a different number (about 6e-4 apart at these caps), so do not
// "fix" this kernel to match a paraphrase of it. One thread per element, gate
// and up adjacent in the gate-up buffer's own layout (row `i` = gate, row
// `i + inter` = up), so the caller passes the two base offsets.
kernel void inkling_softcapped_swiglu_f32(
    device const float* gateUp [[buffer(0)]],
    device float* outVector [[buffer(1)]],
    constant uint32_t& intermediate [[buffer(2)]],
    constant float& gateSoftcap [[buffer(3)]],
    constant float& upSoftcap [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= intermediate) { return; }
    float gate = gateUp[gid];
    float up = gateUp[intermediate + gid];
    float gated = tanh(gate / gateSoftcap) * gateSoftcap;
    float activated = gated * (1.0f / (1.0f + exp(-gate)));
    outVector[gid] = activated * (tanh(up / upSoftcap) * upSoftcap);
}

// The short convolution's static form for one channel:
// `(sum_k taps[k] * x[t - k] + x[t]) / sqrt(kernel + 1)`, taps in STORED conv1d
// order (oldest first), rows of history oldest first. One thread per channel.
kernel void inkling_short_conv_f32(
    device const float* current [[buffer(0)]],
    device const float* history [[buffer(1)]],
    device const float* taps [[buffer(2)]],
    device float* outVector [[buffer(3)]],
    constant uint32_t& channels [[buffer(4)]],
    constant uint32_t& tapCount [[buffer(5)]],
    constant uint32_t& historyRows [[buffer(6)]],
    // The history is a RING of `historyDepth` rows whose oldest retained row is
    // `historyBase`; zero depth means a linear buffer (a staged copy), which is
    // why the modulo is guarded rather than assumed.
    constant uint32_t& historyBase [[buffer(7)]],
    constant uint32_t& historyDepth [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= channels) { return; }
    // `kernel` is MSL's own qualifier, so the tap count is named `tapCount`
    // here: a parameter called `kernel` made every declaration after it
    // unparseable.
    float x = current[gid];
    float convolved = 0.0f;
    for (uint tap = 0; tap < tapCount; tap++) {
        uint age = tapCount - 1 - tap;
        float source = 0.0f;
        if (age == 0) {
            source = x;
        } else if (age - 1 < historyRows) {
            uint row = historyRows - 1 - (age - 1);
            uint slot = historyDepth == 0 ? row : (historyBase + row) % historyDepth;
            source = history[slot * channels + gid];
        }
        convolved += taps[gid * tapCount + tap] * source;
    }
    outVector[gid] = (convolved + x) / sqrt((float)(tapCount + 1));
}

// The message gate: `(1 - tanh(forget)) * current + tanh(gain) * message`.
kernel void inkling_message_gate_f32(
    device const float* current [[buffer(0)]],
    device const float* message [[buffer(1)]],
    device const float* forget [[buffer(2)]],
    device const float* gain [[buffer(3)]],
    device float* outVector [[buffer(4)]],
    constant uint32_t& width [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= width) { return; }
    float keep = 1.0f - tanh(forget[gid]);
    outVector[gid] = keep * current[gid] + tanh(gain[gid]) * message[gid];
}

// The block-attention residual read, one threadgroup per query:
// `softmax(q . rmsnorm(row) / sqrt(width)) . rmsnorm(row)` over every stack row
// plus the current partial. `stackRows` is the stack's own count; the partial
// is row `stackRows`.
//
// Three passes, each row costing two reductions (its norm, then its dot): the
// max, the denominator, then the weighted sum. Recomputing the norm per pass
// is deliberate -- staging ~50 normalized rows of 2,304 floats would need
// 460 KB of threadgroup memory, which the device does not have.
kernel void inkling_block_read_f32(
    device const float* stack [[buffer(0)]],
    device const float* partial [[buffer(1)]],
    device const float* queries [[buffer(2)]],
    device float* outVector [[buffer(3)]],
    constant uint32_t& stackRows [[buffer(4)]],
    constant uint32_t& width [[buffer(5)]],
    threadgroup float* sharedWarpSums [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint queryIndex [[threadgroup_position_in_grid]]
) {
    uint rows = stackRows + 1;
    device const float* query = queries + ((uint64_t)queryIndex * width);
    device float* out = outVector + ((uint64_t)queryIndex * width);

    // Every row's score and weight, computed ONCE and held per thread: each
    // score is two threadgroup reductions, so recomputing one inside the
    // element loop below would interleave reductions from different lanes'
    // iterations and read a shared buffer mid-reduction. `rows` is the
    // attention-residual stack, tens of entries, so a per-thread array is cheap.
    // The two per-row arrays are sized by the STACK, not by a literal: the
    // host allocates `32 + 2 * rows` floats, and a fixed 64-slot region meant a
    // config with more residual blocks wrote past it (threadgroup memory, so
    // there is no fault to catch it -- the next kernel's scratch).
    threadgroup float* weights = sharedWarpSums + 32;
    threadgroup float* inverses = weights + rows;

    float localMax = -INFINITY;
    for (uint row = 0; row < rows; row++) {
        device const float* source = row < stackRows ? stack + ((uint64_t)row * width) : partial;
        float squareSum = 0.0f;
        for (uint i = tid; i < width; i += tgSize) { squareSum += source[i] * source[i]; }
        float total = threadgroup_reduce_sum(squareSum, sharedWarpSums, tid, tgSize);
        float invRms = rsqrt(total / (float)width + 1e-6f);
        if (tid == 0) { inverses[row] = invRms; }
        float localDot = 0.0f;
        for (uint i = tid; i < width; i += tgSize) { localDot += query[i] * source[i] * invRms; }
        float score = threadgroup_reduce_sum(localDot, sharedWarpSums, tid, tgSize) * rsqrt((float)width);
        localMax = max(localMax, score);
    }
    // The inverses were written by lane 0 above and are read by every lane
    // below; the only thing that ordered them was a later reduction's own
    // barrier, which is no barrier at all for the LAST row when `rows` is 1
    // (nothing runs between its write and the second loop's first read). One
    // barrier here covers every row.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float maximum = localMax;
    float denominator = 0.0f;
    for (uint row = 0; row < rows; row++) {
        device const float* source = row < stackRows ? stack + ((uint64_t)row * width) : partial;
        float localDot = 0.0f;
        for (uint i = tid; i < width; i += tgSize) { localDot += query[i] * source[i] * inverses[row]; }
        float score = threadgroup_reduce_sum(localDot, sharedWarpSums, tid, tgSize) * rsqrt((float)width);
        float weight = exp(score - maximum);
        if (tid == 0) { weights[row] = weight; }
        denominator += weight;
    }
    // `maximum` and the denominator are identical on every lane (each score is
    // reduced, and the sum over rows is complete per lane), so no third
    // reduction is needed -- one would multiply it by the threadgroup size.
    // The barrier is: `weights` is written by lane 0 and read by EVERY lane
    // below, and the last write is not ordered against those reads by anything
    // else (the reduction's own trailing barrier covers an earlier row).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < width; i += tgSize) {
        float accumulator = 0.0f;
        for (uint row = 0; row < rows; row++) {
            device const float* source = row < stackRows ? stack + ((uint64_t)row * width) : partial;
            accumulator += (weights[row] / denominator) * source[i] * inverses[row];
        }
        out[i] = accumulator;
    }
}

// Inkling 2's attention: relative-position bias plus a per-head sink, no RoPE.
// One threadgroup per head; the lanes split the head dimension.
//
//   score(row) = dot(q, key[row]) / sqrt(headDim) + bias(row)
//   bias(row)  = rel[head] . bank[distance(row)]   for 0 <= distance < extent
//   softmax over [scores..., sink[head]]           (the sink has a zero value)
//   out        = sum(row) softmax(row) * value[row]
//
// `keys` and `values` are the visit's own cache, one row per retained
// position, `kvWidth` wide; head `h` reads KV head `h / groups`. The key rows a
// position may attend over are `keyStart..<keyStart + keyRows`, and a row's
// distance is `position - (windowStart + rowOffset)`.
kernel void inkling_attention_f32(
    device const float* query [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device const float* relative [[buffer(3)]],
    device const float* bank [[buffer(4)]],
    device const float* sinkLogits [[buffer(5)]],
    device float* outVector [[buffer(6)]],
    constant uint32_t& heads [[buffer(7)]],
    constant uint32_t& groups [[buffer(8)]],
    constant uint32_t& headDim [[buffer(9)]],
    constant uint32_t& kvWidth [[buffer(10)]],
    constant uint32_t& keyRows [[buffer(11)]],
    constant uint32_t& windowStart [[buffer(12)]],
    constant uint32_t& position [[buffer(13)]],
    constant uint32_t& dRel [[buffer(14)]],
    constant uint32_t& extent [[buffer(15)]],
    device float* scoreDump [[buffer(16)]],
    constant bool& dumpsScores [[buffer(17)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint head [[threadgroup_position_in_grid]]
) {
    if (head >= heads) { return; }
    uint kvHead = head / groups;
    device const float* q = query + ((uint64_t)head * headDim);
    device const float* rel = relative + ((uint64_t)head * dRel);
    device float* out = outVector + ((uint64_t)head * headDim);
    float scaling = rsqrt((float)headDim);

    // Every row's score, then the softmax with the sink appended. The scores
    // are staged in threadgroup memory so the weighted sum does not recompute
    // them (a recompute inside the element loop would interleave reductions).
    // The caller allocates 32 warp sums followed by `keyRows` score slots.
    threadgroup float* scores = shared + 32;
    float localMax = -INFINITY;
    for (uint row = 0; row < keyRows; row++) {
        device const float* key = keys + ((uint64_t)row * kvWidth) + ((uint64_t)kvHead * headDim);
        float localDot = 0.0f;
        for (uint d = tid; d < headDim; d += tgSize) { localDot += q[d] * key[d]; }
        float dot = threadgroup_reduce_sum(localDot, shared, tid, tgSize);
        int distance = (int)position - (int)(windowStart + row);
        float bias = 0.0f;
        if (distance >= 0 && distance < (int)extent) {
            for (uint r = 0; r < dRel; r++) { bias += rel[r] * bank[r * extent + (uint)distance]; }
        }
        float score = dot * scaling + bias;
        // The store must not race the NEXT row's reduction: the helper's last
        // barrier protects its own read, not a write that happens after it.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) { scores[row] = score; }
        // The dump is head 0 only, which is what the host captures: every
        // head's threadgroup 0 would otherwise write the same slots.
        if (dumpsScores && head == 0 && tid == 0) { scoreDump[row] = score; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        localMax = max(localMax, score);
    }
    float maximum = max(localMax, sinkLogits[head]);
    // Not reduced: each score was reduced, so every lane holds the same max.
    float denominator = exp(sinkLogits[head] - maximum);
    for (uint row = 0; row < keyRows; row++) { denominator += exp(scores[row] - maximum); }

    // The value fold keeps FOUR independent accumulators per lane. One
    // accumulator is a dependent chain of `keyRows` adds, which is the defect
    // "DSV4.1 #17" measured on the DeepSeek attention (2.74x there); here the
    // A/B at the published widths (24 heads, 128-wide heads, 1,024 rows) is
    // 1.26x, and the same four chains applied to the SCORE loop are 0.92x
    // because that loop's reduction already breaks the dependency -- so only
    // the fold changed. The sum is the same expression associated differently
    // (measured 3.8e-06 relative against the one-accumulator form).
    uint64_t column = ((uint64_t)kvHead * headDim);
    for (uint d = tid; d < headDim; d += tgSize) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint row = 0;
        for (; row + 4 <= keyRows; row += 4) {
            float w0 = exp(scores[row] - maximum) / denominator;
            float w1 = exp(scores[row + 1] - maximum) / denominator;
            float w2 = exp(scores[row + 2] - maximum) / denominator;
            float w3 = exp(scores[row + 3] - maximum) / denominator;
            a0 += w0 * values[(uint64_t)row * kvWidth + column + d];
            a1 += w1 * values[(uint64_t)(row + 1) * kvWidth + column + d];
            a2 += w2 * values[(uint64_t)(row + 2) * kvWidth + column + d];
            a3 += w3 * values[(uint64_t)(row + 3) * kvWidth + column + d];
        }
        for (; row < keyRows; row++) {
            float weight = exp(scores[row] - maximum) / denominator;
            a0 += weight * values[(uint64_t)row * kvWidth + column + d];
        }
        out[d] = (a0 + a1) + (a2 + a3);
    }
}

// `inkling_attention_f32` over an INT8 KV cache: the same relative bias, the
// same sink and the same value fold, with the rows stored as signed bytes and
// one FP16 scale per (row, KV head). This is DynaMoE's existing KV contract --
// the one `store_kv_cache_fp8` writes and `gqa_attention_decode_fused_fp8`
// reads -- so a row written by either side dequantizes identically.
//
// One scale covers a whole KV head, so it comes out of the sums rather than
// riding every element: the score is `(q . stored) * kScale * scaling` and the
// value fold weights one stored row by `softmax(row) * vScale`. That is the
// arithmetic `gqa_attention_decode_fused_fp8` uses, and the host rule
// (`Inkling2KVQuantization.load`) is `stored * scale` per element, i.e. the
// same number associated differently -- measured at the published widths, the
// reordering is below fp32 resolution of the accumulation.
//
// Everything else is deliberately a copy of the FP32 kernel: the two are
// compared against each other and against the host graph, so a change here that
// is not about storage belongs in both (or in neither).
kernel void inkling_attention_int8_f32(
    device const float* query [[buffer(0)]],
    device const char* keys [[buffer(1)]],
    device const char* values [[buffer(2)]],
    device const half* keyScales [[buffer(3)]],
    device const half* valueScales [[buffer(4)]],
    device const float* relative [[buffer(5)]],
    device const float* bank [[buffer(6)]],
    device const float* sinkLogits [[buffer(7)]],
    device float* outVector [[buffer(8)]],
    constant uint32_t& heads [[buffer(9)]],
    constant uint32_t& groups [[buffer(10)]],
    constant uint32_t& headDim [[buffer(11)]],
    constant uint32_t& kvWidth [[buffer(12)]],
    constant uint32_t& keyRows [[buffer(13)]],
    constant uint32_t& windowStart [[buffer(14)]],
    constant uint32_t& position [[buffer(15)]],
    constant uint32_t& dRel [[buffer(16)]],
    constant uint32_t& extent [[buffer(17)]],
    device float* scoreDump [[buffer(18)]],
    constant bool& dumpsScores [[buffer(19)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint head [[threadgroup_position_in_grid]]
) {
    if (head >= heads || groups == 0) { return; }
    uint kvHeads = heads / groups;
    uint kvHead = head / groups;
    device const float* q = query + ((uint64_t)head * headDim);
    device const float* rel = relative + ((uint64_t)head * dRel);
    device float* out = outVector + ((uint64_t)head * headDim);
    float scaling = rsqrt((float)headDim);

    threadgroup float* scores = shared + 32;
    float localMax = -INFINITY;
    for (uint row = 0; row < keyRows; row++) {
        // 64-bit: a long context times the KV width passes 2^32, and this
        // product is the row's byte-independent element offset into the cache.
        uint64_t keyBase = (uint64_t)row * kvWidth + (uint64_t)kvHead * headDim;
        float currentScale = float(keyScales[(uint64_t)row * kvHeads + kvHead]);
        float localDot = 0.0f;
        for (uint d = tid; d < headDim; d += tgSize) {
            localDot += q[d] * (float(keys[keyBase + d]) * currentScale);
        }
        float dot = threadgroup_reduce_sum(localDot, shared, tid, tgSize);
        int distance = (int)position - (int)(windowStart + row);
        float bias = 0.0f;
        if (distance >= 0 && distance < (int)extent) {
            for (uint r = 0; r < dRel; r++) { bias += rel[r] * bank[r * extent + (uint)distance]; }
        }
        float score = dot * scaling + bias;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) { scores[row] = score; }
        if (dumpsScores && head == 0 && tid == 0) { scoreDump[row] = score; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        localMax = max(localMax, score);
    }
    float maximum = max(localMax, sinkLogits[head]);
    float denominator = exp(sinkLogits[head] - maximum);
    for (uint row = 0; row < keyRows; row++) { denominator += exp(scores[row] - maximum); }

    // Four independent accumulators per lane, for the same reason as the FP32
    // kernel (a single chain is a dependent add per row); each row's value
    // scale rides its own weight rather than the whole fold.
    uint64_t column = ((uint64_t)kvHead * headDim);
    for (uint d = tid; d < headDim; d += tgSize) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint row = 0;
        for (; row + 4 <= keyRows; row += 4) {
            float w0 = exp(scores[row] - maximum) / denominator
                * float(valueScales[(uint64_t)row * kvHeads + kvHead]);
            float w1 = exp(scores[row + 1] - maximum) / denominator
                * float(valueScales[(uint64_t)(row + 1) * kvHeads + kvHead]);
            float w2 = exp(scores[row + 2] - maximum) / denominator
                * float(valueScales[(uint64_t)(row + 2) * kvHeads + kvHead]);
            float w3 = exp(scores[row + 3] - maximum) / denominator
                * float(valueScales[(uint64_t)(row + 3) * kvHeads + kvHead]);
            a0 += w0 * float(values[(uint64_t)row * kvWidth + column + d]);
            a1 += w1 * float(values[(uint64_t)(row + 1) * kvWidth + column + d]);
            a2 += w2 * float(values[(uint64_t)(row + 2) * kvWidth + column + d]);
            a3 += w3 * float(values[(uint64_t)(row + 3) * kvWidth + column + d]);
        }
        for (; row < keyRows; row++) {
            float weight = exp(scores[row] - maximum) / denominator
                * float(valueScales[(uint64_t)row * kvHeads + kvHead]);
            a0 += weight * float(values[(uint64_t)row * kvWidth + column + d]);
        }
        out[d] = (a0 + a1) + (a2 + a3);
    }
}

// `inkling_attention_f32` with its row loop SPLIT across threadgroups.
//
// One threadgroup per (head, split) pair over `chunk` consecutive rows writes
// that split's local max, local denominator and unnormalized value fold into
// `partials`; `inkling_attention_split_combine_f32` rescales the splits by
// their own max and produces the vector the single-threadgroup kernel would
// have produced. The arithmetic inside a split is the shipped kernel's own,
// which is why the two agree to ~1e-5 relative rather than bit for bit: only
// the softmax's association across splits differs.
//
// Why it exists (Inkling 2 slice 31, measured): the shipped kernel is one
// 32-lane threadgroup per head with a serial row loop -- 24 threadgroups, 768
// lanes, a warp reduction and three barriers per row. Over the same rows and
// the same math, splitting measured 13.6x at 1,024 rows, 12.9x at 8,192 at 16
// splits and 24x at 8,192 at 32, with a ONE-SPLIT control at 1.00x, so the
// speedup is the split itself. It also removes the shipped form's staging
// ceiling: that kernel stages every score in threadgroup memory, so 32,768 B
// of it admits only 8,160 rows, while a split stages its chunk.
//
// `partials` is laid out [split][head][headDim + 2]: max, denominator, fold.
// Every (head, split) the caller dispatches has at least one row, so every slot
// is written; the combine still tolerates a -inf max by writing zeros.
kernel void inkling_attention_split_f32(
    device const float* query [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device const float* relative [[buffer(3)]],
    device const float* bank [[buffer(4)]],
    device const float* sinkLogits [[buffer(5)]],
    device float* partials [[buffer(6)]],
    constant uint32_t& heads [[buffer(7)]],
    constant uint32_t& groups [[buffer(8)]],
    constant uint32_t& headDim [[buffer(9)]],
    constant uint32_t& kvWidth [[buffer(10)]],
    constant uint32_t& keyRows [[buffer(11)]],
    constant uint32_t& windowStart [[buffer(12)]],
    constant uint32_t& position [[buffer(13)]],
    constant uint32_t& dRel [[buffer(14)]],
    constant uint32_t& extent [[buffer(15)]],
    constant uint32_t& chunk [[buffer(16)]],
    constant uint32_t& splits [[buffer(17)]],
    device float* scoreDump [[buffer(18)]],
    constant bool& dumpsScores [[buffer(19)]],
    // The visit's FP32 ring, when the rows are read where the host wrote them
    // rather than from a chronological copy: row `i` of the window lives at
    // slot `(ringSlot + i) % ringSlots`. Both zero means the bound buffers are
    // already in position order, which is what a staged copy (and every caller
    // that predates the ring) passes.
    constant uint32_t& ringSlot [[buffer(20)]],
    constant uint32_t& ringSlots [[buffer(21)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    // Metal wants every thread-position attribute scalar or the same vector
    // width, so the (head, split) grid is flattened with the head fastest.
    uint head = group % heads;
    uint split = group / heads;
    if (head >= heads || split >= splits) { return; }
    uint firstRow = split * chunk;
    if (firstRow >= keyRows) { return; }
    uint lastRow = min(firstRow + chunk, keyRows);
    uint kvHead = head / groups;
    device const float* q = query + ((uint64_t)head * headDim);
    device const float* rel = relative + ((uint64_t)head * dRel);
    device float* mine = partials + ((uint64_t)split * heads + head) * (headDim + 2);
    float scaling = rsqrt((float)headDim);
    threadgroup float* scores = shared + 32;

    // The sink joins split 0's max and denominator so it enters the softmax
    // exactly once, which is the single-threadgroup kernel's `maximum`.
    float localMax = split == 0 ? sinkLogits[head] : -INFINITY;
    uint slot = (ringSlots > 0 && ringSlot + firstRow >= ringSlots)
        ? (ringSlot + firstRow) % ringSlots : ringSlot + firstRow;
    for (uint row = firstRow; row < lastRow; row++) {
        device const float* key = keys + ((uint64_t)slot * kvWidth) + ((uint64_t)kvHead * headDim);
        float localDot = 0.0f;
        for (uint d = tid; d < headDim; d += tgSize) { localDot += q[d] * key[d]; }
        float dot = threadgroup_reduce_sum(localDot, shared, tid, tgSize);
        int distance = (int)position - (int)(windowStart + row);
        float bias = 0.0f;
        if (distance >= 0 && distance < (int)extent) {
            for (uint r = 0; r < dRel; r++) { bias += rel[r] * bank[r * extent + (uint)distance]; }
        }
        float score = dot * scaling + bias;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) { scores[row - firstRow] = score; }
        // The dump stays head 0 only and now covers head 0's rows across every
        // split, i.e. the same slots the single-threadgroup kernel fills.
        if (dumpsScores && head == 0 && tid == 0) { scoreDump[row] = score; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        localMax = max(localMax, score);
        slot = (ringSlots > 0 && slot + 1 == ringSlots) ? 0 : slot + 1;
    }

    float denominator = split == 0 ? exp(sinkLogits[head] - localMax) : 0.0f;
    for (uint row = firstRow; row < lastRow; row++) {
        denominator += exp(scores[row - firstRow] - localMax);
    }

    uint64_t column = (uint64_t)kvHead * headDim;
    for (uint d = tid; d < headDim; d += tgSize) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint row = firstRow;
        slot = (ringSlots > 0 && ringSlot + firstRow >= ringSlots)
            ? (ringSlot + firstRow) % ringSlots : ringSlot + firstRow;
        for (; row + 4 <= lastRow; row += 4) {
            uint s0 = slot;
            slot = (ringSlots > 0 && s0 + 1 == ringSlots) ? 0 : s0 + 1;
            uint s1 = slot;
            slot = (ringSlots > 0 && s1 + 1 == ringSlots) ? 0 : s1 + 1;
            uint s2 = slot;
            slot = (ringSlots > 0 && s2 + 1 == ringSlots) ? 0 : s2 + 1;
            uint s3 = slot;
            slot = (ringSlots > 0 && s3 + 1 == ringSlots) ? 0 : s3 + 1;
            a0 += exp(scores[row - firstRow] - localMax)
                * values[(uint64_t)s0 * kvWidth + column + d];
            a1 += exp(scores[row + 1 - firstRow] - localMax)
                * values[(uint64_t)s1 * kvWidth + column + d];
            a2 += exp(scores[row + 2 - firstRow] - localMax)
                * values[(uint64_t)s2 * kvWidth + column + d];
            a3 += exp(scores[row + 3 - firstRow] - localMax)
                * values[(uint64_t)s3 * kvWidth + column + d];
        }
        for (; row < lastRow; row++) {
            a0 += exp(scores[row - firstRow] - localMax)
                * values[(uint64_t)slot * kvWidth + column + d];
            slot = (ringSlots > 0 && slot + 1 == ringSlots) ? 0 : slot + 1;
        }
        mine[2 + d] = (a0 + a1) + (a2 + a3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        mine[0] = localMax;
        mine[1] = denominator;
    }
}

// `inkling_attention_split_f32` with the per-row barrier removed.
//
// Slice 54 measured the barrier, not the lane count: at the published window
// the shipped kernel runs 768 threadgroups of ONE warp, and a single-warp
// threadgroup pays for a reduction it has already done. `threadgroup_reduce_sum`
// is four barriers -- one leading, a shared write, and two around the read --
// to hand back the value `simd_sum` already broadcast to every lane; the score
// staging then adds two more per row. That is six threadgroup barriers a row, on
// a chain where every row waits for the one before it, and the width sweep says
// the kernel is nowhere near its issue rate: widening the threadgroup from 32
// lanes to 64/128/256 costs 0.85x / 0.60x / 0.36x at the window, and pointing
// every query head at ONE KV head (1 MB of rows instead of 8.4) moves the same
// dispatch by 0.2%, so neither lanes nor bytes are the constraint.
//
// So this kernel keeps the shipped arithmetic and stops paying for the same
// softmax weight in every lane:
//
//  * one warp reduces with `simd_sum` alone, which is the value the threadgroup
//    helper computes and returns bit for bit (its warp-0 pass sums the single
//    staged warp total against zeros);
//  * the score is written by lane 0 and read only AFTER the row loop, so the
//    two barriers around each store are hoisted out: one barrier for the whole
//    split, before the denominator and the value fold read `scores`;
//  * `exp(score - max)` is a function of the ROW and the max, never of the
//    output dimension, but the shipped fold calls it from inside its `d` loop
//    -- four times per row at a 128-wide head, in all 32 lanes -- and the
//    denominator loop calls it once per lane per row again. The rows' weights
//    are computed once, into the scores the fold already reads, which is 32
//    SFU calls a threadgroup at the published shape instead of 5,120.
//
// Every lane computes the same `score`, because `simd_sum` broadcasts, so
// `localMax` needs no staging either. Wider threadgroups take the helper and its
// barriers, because a multi-warp reduction genuinely has to stage.
//
// The buffers and the arithmetic are the shipped kernel's own, so the two agree
// to the bit; what changes is how many times the threadgroup synchronizes and
// how many times the exponential is evaluated.
kernel void inkling_attention_split_lean_f32(
    device const float* query [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device const float* relative [[buffer(3)]],
    device const float* bank [[buffer(4)]],
    device const float* sinkLogits [[buffer(5)]],
    device float* partials [[buffer(6)]],
    constant uint32_t& heads [[buffer(7)]],
    constant uint32_t& groups [[buffer(8)]],
    constant uint32_t& headDim [[buffer(9)]],
    constant uint32_t& kvWidth [[buffer(10)]],
    constant uint32_t& keyRows [[buffer(11)]],
    constant uint32_t& windowStart [[buffer(12)]],
    constant uint32_t& position [[buffer(13)]],
    constant uint32_t& dRel [[buffer(14)]],
    constant uint32_t& extent [[buffer(15)]],
    constant uint32_t& chunk [[buffer(16)]],
    constant uint32_t& splits [[buffer(17)]],
    device float* scoreDump [[buffer(18)]],
    constant bool& dumpsScores [[buffer(19)]],
    constant uint32_t& ringSlot [[buffer(20)]],
    constant uint32_t& ringSlots [[buffer(21)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    uint head = group % heads;
    uint split = group / heads;
    if (head >= heads || split >= splits) { return; }
    uint firstRow = split * chunk;
    if (firstRow >= keyRows) { return; }
    uint lastRow = min(firstRow + chunk, keyRows);
    uint kvHead = head / groups;
    device const float* q = query + ((uint64_t)head * headDim);
    device const float* rel = relative + ((uint64_t)head * dRel);
    device float* mine = partials + ((uint64_t)split * heads + head) * (headDim + 2);
    float scaling = rsqrt((float)headDim);
    threadgroup float* scores = shared + 32;
    bool singleWarp = tgSize == 32;

    float localMax = split == 0 ? sinkLogits[head] : -INFINITY;
    uint slot = (ringSlots > 0 && ringSlot + firstRow >= ringSlots)
        ? (ringSlot + firstRow) % ringSlots : ringSlot + firstRow;
    for (uint row = firstRow; row < lastRow; row++) {
        device const float* key = keys + ((uint64_t)slot * kvWidth) + ((uint64_t)kvHead * headDim);
        float localDot = 0.0f;
        for (uint d = tid; d < headDim; d += tgSize) { localDot += q[d] * key[d]; }
        // One warp: the helper's shared round trip returns exactly this value.
        float dot = singleWarp
            ? simd_sum(localDot)
            : threadgroup_reduce_sum(localDot, shared, tid, tgSize);
        int distance = (int)position - (int)(windowStart + row);
        float bias = 0.0f;
        if (distance >= 0 && distance < (int)extent) {
            for (uint r = 0; r < dRel; r++) { bias += rel[r] * bank[r * extent + (uint)distance]; }
        }
        float score = dot * scaling + bias;
        // Nobody reads `scores` until the fold below, so the store needs no
        // barrier of its own: the one after the loop orders it for the whole
        // threadgroup.
        if (tid == 0) {
            scores[row - firstRow] = score;
            if (dumpsScores && head == 0) { scoreDump[row] = score; }
        }
        localMax = max(localMax, score);
        slot = (ringSlots > 0 && slot + 1 == ringSlots) ? 0 : slot + 1;
    }

    // One softmax weight per row, in the row's own slot: the same value the
    // shipped kernel recomputes in every lane and every output dimension, and
    // the same association -- the denominator still accumulates left to right
    // over rows, and the fold still multiplies by the same float.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rowCount = lastRow - firstRow;
    for (uint index = tid; index < rowCount; index += tgSize) {
        scores[index] = exp(scores[index] - localMax);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float denominator = split == 0 ? exp(sinkLogits[head] - localMax) : 0.0f;
    for (uint row = firstRow; row < lastRow; row++) {
        denominator += scores[row - firstRow];
    }

    uint64_t column = (uint64_t)kvHead * headDim;
    for (uint d = tid; d < headDim; d += tgSize) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint row = firstRow;
        slot = (ringSlots > 0 && ringSlot + firstRow >= ringSlots)
            ? (ringSlot + firstRow) % ringSlots : ringSlot + firstRow;
        for (; row + 4 <= lastRow; row += 4) {
            uint s0 = slot;
            slot = (ringSlots > 0 && s0 + 1 == ringSlots) ? 0 : s0 + 1;
            uint s1 = slot;
            slot = (ringSlots > 0 && s1 + 1 == ringSlots) ? 0 : s1 + 1;
            uint s2 = slot;
            slot = (ringSlots > 0 && s2 + 1 == ringSlots) ? 0 : s2 + 1;
            uint s3 = slot;
            slot = (ringSlots > 0 && s3 + 1 == ringSlots) ? 0 : s3 + 1;
            a0 += scores[row - firstRow] * values[(uint64_t)s0 * kvWidth + column + d];
            a1 += scores[row + 1 - firstRow] * values[(uint64_t)s1 * kvWidth + column + d];
            a2 += scores[row + 2 - firstRow] * values[(uint64_t)s2 * kvWidth + column + d];
            a3 += scores[row + 3 - firstRow] * values[(uint64_t)s3 * kvWidth + column + d];
        }
        for (; row < lastRow; row++) {
            a0 += scores[row - firstRow] * values[(uint64_t)slot * kvWidth + column + d];
            slot = (ringSlots > 0 && slot + 1 == ringSlots) ? 0 : slot + 1;
        }
        mine[2 + d] = (a0 + a1) + (a2 + a3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        mine[0] = localMax;
        mine[1] = denominator;
    }
}

// `inkling_attention_split_lean_f32` with TWO rows in flight per pass.
//
// The width sweep says the threadgroup's SLOTS are this kernel's scarce
// resource, not its lanes: widening 32 lanes to 64/128/256 costs 0.86x / 0.61x
// / 0.38x on identical work, because a wider threadgroup is one fewer
// independent chain for a core to switch to. Removing barriers and the
// redundant exponential was worth 1.05x, and pointing every query head at one
// KV head (1 MB of rows instead of 8.4) moved nothing. What that leaves is the
// row loop itself, which is serial for no reason: nothing in one row depends on
// the previous row -- the ring slot is an index, the max is a max, and the
// scores go to their own slots -- so two rows can be in flight and their dots,
// biases and value reads interleave.
//
// The arithmetic per row is unchanged and in the same order, so this kernel's
// answer is the shipped kernel's BIT for bit: the two dot products are reduced
// by two independent `simd_sum` calls, each bias keeps its own 16-term chain,
// and `localMax` takes `max(max(localMax, a), b)`, which a max's exactness makes
// immune to the grouping. The fold below is lean's, untouched.
kernel void inkling_attention_split_pair_f32(
    device const float* query [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device const float* relative [[buffer(3)]],
    device const float* bank [[buffer(4)]],
    device const float* sinkLogits [[buffer(5)]],
    device float* partials [[buffer(6)]],
    constant uint32_t& heads [[buffer(7)]],
    constant uint32_t& groups [[buffer(8)]],
    constant uint32_t& headDim [[buffer(9)]],
    constant uint32_t& kvWidth [[buffer(10)]],
    constant uint32_t& keyRows [[buffer(11)]],
    constant uint32_t& windowStart [[buffer(12)]],
    constant uint32_t& position [[buffer(13)]],
    constant uint32_t& dRel [[buffer(14)]],
    constant uint32_t& extent [[buffer(15)]],
    constant uint32_t& chunk [[buffer(16)]],
    constant uint32_t& splits [[buffer(17)]],
    device float* scoreDump [[buffer(18)]],
    constant bool& dumpsScores [[buffer(19)]],
    constant uint32_t& ringSlot [[buffer(20)]],
    constant uint32_t& ringSlots [[buffer(21)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    uint head = group % heads;
    uint split = group / heads;
    if (head >= heads || split >= splits) { return; }
    uint firstRow = split * chunk;
    if (firstRow >= keyRows) { return; }
    uint lastRow = min(firstRow + chunk, keyRows);
    uint kvHead = head / groups;
    device const float* q = query + ((uint64_t)head * headDim);
    device const float* rel = relative + ((uint64_t)head * dRel);
    device float* mine = partials + ((uint64_t)split * heads + head) * (headDim + 2);
    float scaling = rsqrt((float)headDim);
    threadgroup float* scores = shared + 32;
    bool singleWarp = tgSize == 32;

    float localMax = split == 0 ? sinkLogits[head] : -INFINITY;
    uint slot = (ringSlots > 0 && ringSlot + firstRow >= ringSlots)
        ? (ringSlot + firstRow) % ringSlots : ringSlot + firstRow;
    uint row = firstRow;
    // Two rows a pass: every step of one is independent of the other's, so the
    // pair's dots, biases and value reads interleave instead of each waiting for
    // the one before it -- which is what a single-warp threadgroup cannot do
    // across threadgroups when a core holds only a few of them.
    for (; row + 1 < lastRow; row += 2) {
        uint slot0 = slot;
        uint slot1 = (ringSlots > 0 && slot0 + 1 == ringSlots) ? 0 : slot0 + 1;
        slot = (ringSlots > 0 && slot1 + 1 == ringSlots) ? 0 : slot1 + 1;
        device const float* key0 = keys + ((uint64_t)slot0 * kvWidth) + ((uint64_t)kvHead * headDim);
        device const float* key1 = keys + ((uint64_t)slot1 * kvWidth) + ((uint64_t)kvHead * headDim);
        float dot0Local = 0.0f, dot1Local = 0.0f;
        for (uint d = tid; d < headDim; d += tgSize) {
            dot0Local += q[d] * key0[d];
            dot1Local += q[d] * key1[d];
        }
        float dot0, dot1;
        if (singleWarp) {
            // Two independent collectives: the shuffles of one do not wait on
            // the other's result.
            dot0 = simd_sum(dot0Local);
            dot1 = simd_sum(dot1Local);
        } else {
            dot0 = threadgroup_reduce_sum(dot0Local, shared, tid, tgSize);
            dot1 = threadgroup_reduce_sum(dot1Local, shared, tid, tgSize);
        }
        int distance0 = (int)position - (int)(windowStart + row);
        int distance1 = distance0 - 1;
        float bias0 = 0.0f, bias1 = 0.0f;
        if (distance0 >= 0 && distance0 < (int)extent) {
            for (uint r = 0; r < dRel; r++) { bias0 += rel[r] * bank[r * extent + (uint)distance0]; }
        }
        if (distance1 >= 0 && distance1 < (int)extent) {
            for (uint r = 0; r < dRel; r++) { bias1 += rel[r] * bank[r * extent + (uint)distance1]; }
        }
        float score0 = dot0 * scaling + bias0;
        float score1 = dot1 * scaling + bias1;
        // Nobody reads `scores` until the fold below, so these stores need no
        // barrier of their own: the one after the loop orders them.
        if (tid == 0) {
            scores[row - firstRow] = score0;
            scores[row + 1 - firstRow] = score1;
            if (dumpsScores && head == 0) {
                scoreDump[row] = score0;
                scoreDump[row + 1] = score1;
            }
        }
        localMax = max(localMax, max(score0, score1));
    }
    // An odd row count leaves the last row on its own.
    for (; row < lastRow; row++) {
        device const float* key = keys + ((uint64_t)slot * kvWidth) + ((uint64_t)kvHead * headDim);
        float localDot = 0.0f;
        for (uint d = tid; d < headDim; d += tgSize) { localDot += q[d] * key[d]; }
        float dot = singleWarp
            ? simd_sum(localDot)
            : threadgroup_reduce_sum(localDot, shared, tid, tgSize);
        int distance = (int)position - (int)(windowStart + row);
        float bias = 0.0f;
        if (distance >= 0 && distance < (int)extent) {
            for (uint r = 0; r < dRel; r++) { bias += rel[r] * bank[r * extent + (uint)distance]; }
        }
        float score = dot * scaling + bias;
        if (tid == 0) {
            scores[row - firstRow] = score;
            if (dumpsScores && head == 0) { scoreDump[row] = score; }
        }
        localMax = max(localMax, score);
        slot = (ringSlots > 0 && slot + 1 == ringSlots) ? 0 : slot + 1;
    }

    // One softmax weight per row, in the row's own slot: the same value the
    // shipped kernel recomputes in every lane and every output dimension, and
    // the same association -- the denominator still accumulates left to right
    // over rows, and the fold still multiplies by the same float.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rowCount = lastRow - firstRow;
    for (uint index = tid; index < rowCount; index += tgSize) {
        scores[index] = exp(scores[index] - localMax);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float denominator = split == 0 ? exp(sinkLogits[head] - localMax) : 0.0f;
    for (uint row = firstRow; row < lastRow; row++) {
        denominator += scores[row - firstRow];
    }

    uint64_t column = (uint64_t)kvHead * headDim;
    for (uint d = tid; d < headDim; d += tgSize) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint row = firstRow;
        slot = (ringSlots > 0 && ringSlot + firstRow >= ringSlots)
            ? (ringSlot + firstRow) % ringSlots : ringSlot + firstRow;
        for (; row + 4 <= lastRow; row += 4) {
            uint s0 = slot;
            slot = (ringSlots > 0 && s0 + 1 == ringSlots) ? 0 : s0 + 1;
            uint s1 = slot;
            slot = (ringSlots > 0 && s1 + 1 == ringSlots) ? 0 : s1 + 1;
            uint s2 = slot;
            slot = (ringSlots > 0 && s2 + 1 == ringSlots) ? 0 : s2 + 1;
            uint s3 = slot;
            slot = (ringSlots > 0 && s3 + 1 == ringSlots) ? 0 : s3 + 1;
            a0 += scores[row - firstRow] * values[(uint64_t)s0 * kvWidth + column + d];
            a1 += scores[row + 1 - firstRow] * values[(uint64_t)s1 * kvWidth + column + d];
            a2 += scores[row + 2 - firstRow] * values[(uint64_t)s2 * kvWidth + column + d];
            a3 += scores[row + 3 - firstRow] * values[(uint64_t)s3 * kvWidth + column + d];
        }
        for (; row < lastRow; row++) {
            a0 += scores[row - firstRow] * values[(uint64_t)slot * kvWidth + column + d];
            slot = (ringSlots > 0 && slot + 1 == ringSlots) ? 0 : slot + 1;
        }
        mine[2 + d] = (a0 + a1) + (a2 + a3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        mine[0] = localMax;
        mine[1] = denominator;
    }
}

/// One row's relative bias, with its `dRel`-term dot RE-ASSOCIATED across the
/// warp (slice 60).
///
/// The shipped split kernels give EVERY lane the same sequential chain, so a
/// 16-term dot is 16 dependent FMAs and 16 loads per lane and the warp computes
/// the same value 32 times. Here lane `l` owns term `l` (and `l + 32`, ...),
/// each lane multiplies one term, and a single `simd_sum` folds the warp -- one
/// product a lane at the published `dRel` of 16, then a tree instead of a chain.
/// The dot product is the same one summed in a different order, so the result is
/// a rounding-class apart from the sequential form rather than its bits (the
/// 2.5e-07-class difference slice 54 recorded when a re-association was last
/// proposed).
///
/// `singleWarp` is uniform across the dispatch. A wider threadgroup falls back
/// to the sequential chain because `simd_sum` only folds a warp, and a width
/// that needed a cross-warp staging round would pay the barriers this exists to
/// avoid -- the width is not the shipped form in any case (slice 54 measured it
/// losing 0.86x / 0.61x / 0.38x at 64 / 128 / 256 lanes).
inline float relative_bias_lanes(
    device const float* rel,
    device const float* bank,
    int distance,
    uint dRel,
    uint extent,
    uint tid,
    bool singleWarp
) {
    if (distance < 0 || distance >= (int)extent) { return 0.0f; }
    if (!singleWarp) {
        float bias = 0.0f;
        for (uint r = 0; r < dRel; r++) {
            bias += rel[r] * bank[r * extent + (uint)distance];
        }
        return bias;
    }
    float partial = 0.0f;
    for (uint r = tid; r < dRel; r += 32) {
        partial += rel[r] * bank[r * extent + (uint)distance];
    }
    return simd_sum(partial);
}

// `inkling_attention_split_pair_f32` with FOUR rows in flight per pass.
//
// The pair measured 1.19x on identical work and a bit-identical answer, which
// says the row loop's serialization -- not its lanes, not its bytes, not its
// barriers -- is what the kernel was paying. This asks where the knee is: four
// rows per pass doubles the independent chains again, at the cost of the
// registers two more dots and two more biases occupy in a 32-lane threadgroup.
//
// The arithmetic per row is the pair's, unchanged, so the answer is the shipped
// kernel's BIT for bit as well.
kernel void inkling_attention_split_quad_f32(
    device const float* query [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device const float* relative [[buffer(3)]],
    device const float* bank [[buffer(4)]],
    device const float* sinkLogits [[buffer(5)]],
    device float* partials [[buffer(6)]],
    constant uint32_t& heads [[buffer(7)]],
    constant uint32_t& groups [[buffer(8)]],
    constant uint32_t& headDim [[buffer(9)]],
    constant uint32_t& kvWidth [[buffer(10)]],
    constant uint32_t& keyRows [[buffer(11)]],
    constant uint32_t& windowStart [[buffer(12)]],
    constant uint32_t& position [[buffer(13)]],
    constant uint32_t& dRel [[buffer(14)]],
    constant uint32_t& extent [[buffer(15)]],
    constant uint32_t& chunk [[buffer(16)]],
    constant uint32_t& splits [[buffer(17)]],
    device float* scoreDump [[buffer(18)]],
    constant bool& dumpsScores [[buffer(19)]],
    constant uint32_t& ringSlot [[buffer(20)]],
    constant uint32_t& ringSlots [[buffer(21)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    uint head = group % heads;
    uint split = group / heads;
    if (head >= heads || split >= splits) { return; }
    uint firstRow = split * chunk;
    if (firstRow >= keyRows) { return; }
    uint lastRow = min(firstRow + chunk, keyRows);
    uint kvHead = head / groups;
    device const float* q = query + ((uint64_t)head * headDim);
    device const float* rel = relative + ((uint64_t)head * dRel);
    device float* mine = partials + ((uint64_t)split * heads + head) * (headDim + 2);
    float scaling = rsqrt((float)headDim);
    threadgroup float* scores = shared + 32;
    bool singleWarp = tgSize == 32;

    float localMax = split == 0 ? sinkLogits[head] : -INFINITY;
    uint slot = (ringSlots > 0 && ringSlot + firstRow >= ringSlots)
        ? (ringSlot + firstRow) % ringSlots : ringSlot + firstRow;
    uint row = firstRow;
    // Four rows a pass: the same argument as the pair, taken to four and
    // checked against it so the knee is measured rather than assumed.
    for (; row + 4 <= lastRow; row += 4) {
        uint slot0 = slot;
        uint slot1 = (ringSlots > 0 && slot0 + 1 == ringSlots) ? 0 : slot0 + 1;
        uint slot2 = (ringSlots > 0 && slot1 + 1 == ringSlots) ? 0 : slot1 + 1;
        uint slot3 = (ringSlots > 0 && slot2 + 1 == ringSlots) ? 0 : slot2 + 1;
        slot = (ringSlots > 0 && slot3 + 1 == ringSlots) ? 0 : slot3 + 1;
        device const float* key0 = keys + ((uint64_t)slot0 * kvWidth) + ((uint64_t)kvHead * headDim);
        device const float* key1 = keys + ((uint64_t)slot1 * kvWidth) + ((uint64_t)kvHead * headDim);
        device const float* key2 = keys + ((uint64_t)slot2 * kvWidth) + ((uint64_t)kvHead * headDim);
        device const float* key3 = keys + ((uint64_t)slot3 * kvWidth) + ((uint64_t)kvHead * headDim);
        float local0 = 0.0f, local1 = 0.0f, local2 = 0.0f, local3 = 0.0f;
        for (uint d = tid; d < headDim; d += tgSize) {
            local0 += q[d] * key0[d];
            local1 += q[d] * key1[d];
            local2 += q[d] * key2[d];
            local3 += q[d] * key3[d];
        }
        float dot0, dot1, dot2, dot3;
        if (singleWarp) {
            dot0 = simd_sum(local0);
            dot1 = simd_sum(local1);
            dot2 = simd_sum(local2);
            dot3 = simd_sum(local3);
        } else {
            dot0 = threadgroup_reduce_sum(local0, shared, tid, tgSize);
            dot1 = threadgroup_reduce_sum(local1, shared, tid, tgSize);
            dot2 = threadgroup_reduce_sum(local2, shared, tid, tgSize);
            dot3 = threadgroup_reduce_sum(local3, shared, tid, tgSize);
        }
        int distance0 = (int)position - (int)(windowStart + row);
        float bias0 = 0.0f, bias1 = 0.0f, bias2 = 0.0f, bias3 = 0.0f;
        if (distance0 >= 0 && distance0 < (int)extent) {
            for (uint r = 0; r < dRel; r++) { bias0 += rel[r] * bank[r * extent + (uint)distance0]; }
        }
        int distance1 = distance0 - 1;
        if (distance1 >= 0 && distance1 < (int)extent) {
            for (uint r = 0; r < dRel; r++) { bias1 += rel[r] * bank[r * extent + (uint)distance1]; }
        }
        int distance2 = distance0 - 2;
        if (distance2 >= 0 && distance2 < (int)extent) {
            for (uint r = 0; r < dRel; r++) { bias2 += rel[r] * bank[r * extent + (uint)distance2]; }
        }
        int distance3 = distance0 - 3;
        if (distance3 >= 0 && distance3 < (int)extent) {
            for (uint r = 0; r < dRel; r++) { bias3 += rel[r] * bank[r * extent + (uint)distance3]; }
        }
        float score0 = dot0 * scaling + bias0;
        float score1 = dot1 * scaling + bias1;
        float score2 = dot2 * scaling + bias2;
        float score3 = dot3 * scaling + bias3;
        if (tid == 0) {
            scores[row - firstRow] = score0;
            scores[row + 1 - firstRow] = score1;
            scores[row + 2 - firstRow] = score2;
            scores[row + 3 - firstRow] = score3;
            if (dumpsScores && head == 0) {
                scoreDump[row] = score0;
                scoreDump[row + 1] = score1;
                scoreDump[row + 2] = score2;
                scoreDump[row + 3] = score3;
            }
        }
        localMax = max(max(localMax, max(score0, score1)), max(score2, score3));
    }
    // The rows a quad pass could not fill -- up to three, and ALL of them when
    // a split stages fewer than four -- take the single-row path. Without it the
    // tail slots keep whatever the buffer held, which reads as a finite wrong
    // answer at a 5-row chunk and as NaN when the whole split is tail.
    for (; row < lastRow; row++) {
        device const float* key = keys + ((uint64_t)slot * kvWidth) + ((uint64_t)kvHead * headDim);
        float localDot = 0.0f;
        for (uint d = tid; d < headDim; d += tgSize) { localDot += q[d] * key[d]; }
        float dot = singleWarp
            ? simd_sum(localDot)
            : threadgroup_reduce_sum(localDot, shared, tid, tgSize);
        int distance = (int)position - (int)(windowStart + row);
        float bias = 0.0f;
        if (distance >= 0 && distance < (int)extent) {
            for (uint r = 0; r < dRel; r++) { bias += rel[r] * bank[r * extent + (uint)distance]; }
        }
        float score = dot * scaling + bias;
        if (tid == 0) {
            scores[row - firstRow] = score;
            if (dumpsScores && head == 0) { scoreDump[row] = score; }
        }
        localMax = max(localMax, score);
        slot = (ringSlots > 0 && slot + 1 == ringSlots) ? 0 : slot + 1;
    }
    // One softmax weight per row, in the row's own slot: the same value the
    // shipped kernel recomputes in every lane and every output dimension, and
    // the same association -- the denominator still accumulates left to right
    // over rows, and the fold still multiplies by the same float.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rowCount = lastRow - firstRow;
    for (uint index = tid; index < rowCount; index += tgSize) {
        scores[index] = exp(scores[index] - localMax);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float denominator = split == 0 ? exp(sinkLogits[head] - localMax) : 0.0f;
    for (uint row = firstRow; row < lastRow; row++) {
        denominator += scores[row - firstRow];
    }

    uint64_t column = (uint64_t)kvHead * headDim;
    for (uint d = tid; d < headDim; d += tgSize) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint row = firstRow;
        slot = (ringSlots > 0 && ringSlot + firstRow >= ringSlots)
            ? (ringSlot + firstRow) % ringSlots : ringSlot + firstRow;
        for (; row + 4 <= lastRow; row += 4) {
            uint s0 = slot;
            slot = (ringSlots > 0 && s0 + 1 == ringSlots) ? 0 : s0 + 1;
            uint s1 = slot;
            slot = (ringSlots > 0 && s1 + 1 == ringSlots) ? 0 : s1 + 1;
            uint s2 = slot;
            slot = (ringSlots > 0 && s2 + 1 == ringSlots) ? 0 : s2 + 1;
            uint s3 = slot;
            slot = (ringSlots > 0 && s3 + 1 == ringSlots) ? 0 : s3 + 1;
            a0 += scores[row - firstRow] * values[(uint64_t)s0 * kvWidth + column + d];
            a1 += scores[row + 1 - firstRow] * values[(uint64_t)s1 * kvWidth + column + d];
            a2 += scores[row + 2 - firstRow] * values[(uint64_t)s2 * kvWidth + column + d];
            a3 += scores[row + 3 - firstRow] * values[(uint64_t)s3 * kvWidth + column + d];
        }
        for (; row < lastRow; row++) {
            a0 += scores[row - firstRow] * values[(uint64_t)slot * kvWidth + column + d];
            slot = (ringSlots > 0 && slot + 1 == ringSlots) ? 0 : slot + 1;
        }
        mine[2 + d] = (a0 + a1) + (a2 + a3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        mine[0] = localMax;
        mine[1] = denominator;
    }
}
// `inkling_attention_split_quad_f32` with the relative bias RE-ASSOCIATED
// across the warp (slice 60).
//
// Slice 54 shipped the four-row pass and recorded this as the row's longest
// serial piece: every lane computed the same 16-term bias chain, four chains a
// pass, which is 64 dependent FMAs and 64 loads a lane for four values the warp
// only needs once. Lane `l` now owns term `l`, and one `simd_sum` per row folds
// the warp -- the same dot product in a tree order, so the answer is a
// rounding-class apart from the sequential form rather than identical to it.
//
// Everything else is the quad kernel unchanged, including the four-row pass,
// the single-row tail (a split whose chunk is not a multiple of four still runs
// it) and the value fold's association.
kernel void inkling_attention_split_quad_lanes_f32(
    device const float* query [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device const float* relative [[buffer(3)]],
    device const float* bank [[buffer(4)]],
    device const float* sinkLogits [[buffer(5)]],
    device float* partials [[buffer(6)]],
    constant uint32_t& heads [[buffer(7)]],
    constant uint32_t& groups [[buffer(8)]],
    constant uint32_t& headDim [[buffer(9)]],
    constant uint32_t& kvWidth [[buffer(10)]],
    constant uint32_t& keyRows [[buffer(11)]],
    constant uint32_t& windowStart [[buffer(12)]],
    constant uint32_t& position [[buffer(13)]],
    constant uint32_t& dRel [[buffer(14)]],
    constant uint32_t& extent [[buffer(15)]],
    constant uint32_t& chunk [[buffer(16)]],
    constant uint32_t& splits [[buffer(17)]],
    device float* scoreDump [[buffer(18)]],
    constant bool& dumpsScores [[buffer(19)]],
    constant uint32_t& ringSlot [[buffer(20)]],
    constant uint32_t& ringSlots [[buffer(21)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    uint head = group % heads;
    uint split = group / heads;
    if (head >= heads || split >= splits) { return; }
    uint firstRow = split * chunk;
    if (firstRow >= keyRows) { return; }
    uint lastRow = min(firstRow + chunk, keyRows);
    uint kvHead = head / groups;
    device const float* q = query + ((uint64_t)head * headDim);
    device const float* rel = relative + ((uint64_t)head * dRel);
    device float* mine = partials + ((uint64_t)split * heads + head) * (headDim + 2);
    float scaling = rsqrt((float)headDim);
    threadgroup float* scores = shared + 32;
    bool singleWarp = tgSize == 32;

    float localMax = split == 0 ? sinkLogits[head] : -INFINITY;
    uint slot = (ringSlots > 0 && ringSlot + firstRow >= ringSlots)
        ? (ringSlot + firstRow) % ringSlots : ringSlot + firstRow;
    uint row = firstRow;
    // Four rows a pass: the same argument as the pair, taken to four and
    // checked against it so the knee is measured rather than assumed.
    for (; row + 4 <= lastRow; row += 4) {
        uint slot0 = slot;
        uint slot1 = (ringSlots > 0 && slot0 + 1 == ringSlots) ? 0 : slot0 + 1;
        uint slot2 = (ringSlots > 0 && slot1 + 1 == ringSlots) ? 0 : slot1 + 1;
        uint slot3 = (ringSlots > 0 && slot2 + 1 == ringSlots) ? 0 : slot2 + 1;
        slot = (ringSlots > 0 && slot3 + 1 == ringSlots) ? 0 : slot3 + 1;
        device const float* key0 = keys + ((uint64_t)slot0 * kvWidth) + ((uint64_t)kvHead * headDim);
        device const float* key1 = keys + ((uint64_t)slot1 * kvWidth) + ((uint64_t)kvHead * headDim);
        device const float* key2 = keys + ((uint64_t)slot2 * kvWidth) + ((uint64_t)kvHead * headDim);
        device const float* key3 = keys + ((uint64_t)slot3 * kvWidth) + ((uint64_t)kvHead * headDim);
        float local0 = 0.0f, local1 = 0.0f, local2 = 0.0f, local3 = 0.0f;
        for (uint d = tid; d < headDim; d += tgSize) {
            local0 += q[d] * key0[d];
            local1 += q[d] * key1[d];
            local2 += q[d] * key2[d];
            local3 += q[d] * key3[d];
        }
        float dot0, dot1, dot2, dot3;
        if (singleWarp) {
            dot0 = simd_sum(local0);
            dot1 = simd_sum(local1);
            dot2 = simd_sum(local2);
            dot3 = simd_sum(local3);
        } else {
            dot0 = threadgroup_reduce_sum(local0, shared, tid, tgSize);
            dot1 = threadgroup_reduce_sum(local1, shared, tid, tgSize);
            dot2 = threadgroup_reduce_sum(local2, shared, tid, tgSize);
            dot3 = threadgroup_reduce_sum(local3, shared, tid, tgSize);
        }
        int distance0 = (int)position - (int)(windowStart + row);
        float bias0 = relative_bias_lanes(rel, bank, distance0, dRel, extent, tid, singleWarp);
        float bias1 = relative_bias_lanes(rel, bank, distance0 - 1, dRel, extent, tid, singleWarp);
        float bias2 = relative_bias_lanes(rel, bank, distance0 - 2, dRel, extent, tid, singleWarp);
        float bias3 = relative_bias_lanes(rel, bank, distance0 - 3, dRel, extent, tid, singleWarp);
        float score0 = dot0 * scaling + bias0;
        float score1 = dot1 * scaling + bias1;
        float score2 = dot2 * scaling + bias2;
        float score3 = dot3 * scaling + bias3;
        if (tid == 0) {
            scores[row - firstRow] = score0;
            scores[row + 1 - firstRow] = score1;
            scores[row + 2 - firstRow] = score2;
            scores[row + 3 - firstRow] = score3;
            if (dumpsScores && head == 0) {
                scoreDump[row] = score0;
                scoreDump[row + 1] = score1;
                scoreDump[row + 2] = score2;
                scoreDump[row + 3] = score3;
            }
        }
        localMax = max(max(localMax, max(score0, score1)), max(score2, score3));
    }
    // The rows a quad pass could not fill -- up to three, and ALL of them when
    // a split stages fewer than four -- take the single-row path. Without it the
    // tail slots keep whatever the buffer held, which reads as a finite wrong
    // answer at a 5-row chunk and as NaN when the whole split is tail.
    for (; row < lastRow; row++) {
        device const float* key = keys + ((uint64_t)slot * kvWidth) + ((uint64_t)kvHead * headDim);
        float localDot = 0.0f;
        for (uint d = tid; d < headDim; d += tgSize) { localDot += q[d] * key[d]; }
        float dot = singleWarp
            ? simd_sum(localDot)
            : threadgroup_reduce_sum(localDot, shared, tid, tgSize);
        int distance = (int)position - (int)(windowStart + row);
        float bias = relative_bias_lanes(rel, bank, distance, dRel, extent, tid, singleWarp);
        float score = dot * scaling + bias;
        if (tid == 0) {
            scores[row - firstRow] = score;
            if (dumpsScores && head == 0) { scoreDump[row] = score; }
        }
        localMax = max(localMax, score);
        slot = (ringSlots > 0 && slot + 1 == ringSlots) ? 0 : slot + 1;
    }
    // One softmax weight per row, in the row's own slot: the same value the
    // shipped kernel recomputes in every lane and every output dimension, and
    // the same association -- the denominator still accumulates left to right
    // over rows, and the fold still multiplies by the same float.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rowCount = lastRow - firstRow;
    for (uint index = tid; index < rowCount; index += tgSize) {
        scores[index] = exp(scores[index] - localMax);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float denominator = split == 0 ? exp(sinkLogits[head] - localMax) : 0.0f;
    for (uint row = firstRow; row < lastRow; row++) {
        denominator += scores[row - firstRow];
    }

    uint64_t column = (uint64_t)kvHead * headDim;
    for (uint d = tid; d < headDim; d += tgSize) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint row = firstRow;
        slot = (ringSlots > 0 && ringSlot + firstRow >= ringSlots)
            ? (ringSlot + firstRow) % ringSlots : ringSlot + firstRow;
        for (; row + 4 <= lastRow; row += 4) {
            uint s0 = slot;
            slot = (ringSlots > 0 && s0 + 1 == ringSlots) ? 0 : s0 + 1;
            uint s1 = slot;
            slot = (ringSlots > 0 && s1 + 1 == ringSlots) ? 0 : s1 + 1;
            uint s2 = slot;
            slot = (ringSlots > 0 && s2 + 1 == ringSlots) ? 0 : s2 + 1;
            uint s3 = slot;
            slot = (ringSlots > 0 && s3 + 1 == ringSlots) ? 0 : s3 + 1;
            a0 += scores[row - firstRow] * values[(uint64_t)s0 * kvWidth + column + d];
            a1 += scores[row + 1 - firstRow] * values[(uint64_t)s1 * kvWidth + column + d];
            a2 += scores[row + 2 - firstRow] * values[(uint64_t)s2 * kvWidth + column + d];
            a3 += scores[row + 3 - firstRow] * values[(uint64_t)s3 * kvWidth + column + d];
        }
        for (; row < lastRow; row++) {
            a0 += scores[row - firstRow] * values[(uint64_t)slot * kvWidth + column + d];
            slot = (ringSlots > 0 && slot + 1 == ringSlots) ? 0 : slot + 1;
        }
        mine[2 + d] = (a0 + a1) + (a2 + a3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        mine[0] = localMax;
        mine[1] = denominator;
    }
}

/// Helper: `threadgroup_reduce_sum` for three sums at once.
///
/// The grouped attention scores three query heads against one KV head's rows,
/// so one row needs three dot products. Calling the single-value helper three
/// times would pay nine barriers a row; one `simd_sum` per component and ONE
/// staging round pays three, which is what the per-head kernel pays in three
/// threadgroups running in parallel. The leading barrier is the same one the
/// single-value helper carries and for the same reason: every thread reads
/// `sharedWarpSums[0..2]` at the end, so a fast thread must not be able to enter
/// the next reduction before a slow thread has read this one's result.
///
/// PRECONDITION: `sharedWarpSums` holds `3 * ceil(tgSize / 32)` floats. The
/// callers reserve 32 (the same region the single-value helper stages one float
/// a warp in), so this is correct only while `tgSize <= 320`; at a wider
/// threadgroup the staging runs into the caller's `scores` array and silently
/// corrupts the softmax denominator. The host refuses a wider dispatch rather
/// than clamping it.
inline float3 threadgroup_reduce_sum3(
    float3 local, threadgroup float* sharedWarpSums, uint tid, uint tgSize
) {
    float3 warpSum = float3(simd_sum(local.x), simd_sum(local.y), simd_sum(local.z));
    uint warpIdx = tid / 32;
    uint laneIdx = tid % 32;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (laneIdx == 0) {
        sharedWarpSums[warpIdx * 3 + 0] = warpSum.x;
        sharedWarpSums[warpIdx * 3 + 1] = warpSum.y;
        sharedWarpSums[warpIdx * 3 + 2] = warpSum.z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint numWarps = (tgSize + 31) / 32;
    if (warpIdx == 0) {
        float3 mine = (laneIdx < numWarps)
            ? float3(
                sharedWarpSums[laneIdx * 3 + 0],
                sharedWarpSums[laneIdx * 3 + 1],
                sharedWarpSums[laneIdx * 3 + 2]
            )
            : float3(0.0f, 0.0f, 0.0f);
        float3 total = float3(simd_sum(mine.x), simd_sum(mine.y), simd_sum(mine.z));
        if (laneIdx == 0) {
            sharedWarpSums[0] = total.x;
            sharedWarpSums[1] = total.y;
            sharedWarpSums[2] = total.z;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return float3(sharedWarpSums[0], sharedWarpSums[1], sharedWarpSums[2]);
}

// `inkling_attention_split_f32` with the KV read shared by a whole GQA group.
//
// The per-head kernel gives every (query head, split) pair its own threadgroup,
// so the query heads that share a KV head each read the SAME key and value
// rows. At the published geometry -- 24 query heads over 8 KV heads, 128-wide
// heads, a 1,024-row window -- that is three passes over 8.4 MB where one would
// do: 25.2 MB of KV read a visit instead of 8.4. This kernel gives a (KV head,
// split) pair one threadgroup and scores all three of the group's query heads
// from one pass over those rows, so both the key read and the value read happen
// once. The relative bank read is shared for the same reason: it is indexed by
// distance, not by head.
//
// The arithmetic per head is the shipped kernel's own, in the same order -- the
// same lane partition of `headDim`, the same two-tier reduction (widened to
// three sums, so one row's three dots cost ONE staging round and three barriers
// rather than nine), the same four-chain value fold. `partials` keeps the
// layout `inkling_attention_split_combine_f32` already reads,
// [split][head][headDim + 2], so the combine pass is untouched and each head's
// partial is written by the threadgroup that owns its KV head.
//
// Publishing shape only. `groups` must be 3, which is both the sliding and the
// full visit here; the dispatcher refuses any other ratio, because a group this
// kernel did not score would leave a stale partial for the combine to turn into
// a plausible answer. The threadgroup is 32 lanes for the same reason: the
// per-lane accumulator state is three folds wide.
kernel void inkling_attention_split_group_f32(
    device const float* query [[buffer(0)]],
    device const float* keys [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device const float* relative [[buffer(3)]],
    device const float* bank [[buffer(4)]],
    device const float* sinkLogits [[buffer(5)]],
    device float* partials [[buffer(6)]],
    constant uint32_t& heads [[buffer(7)]],
    constant uint32_t& groups [[buffer(8)]],
    constant uint32_t& headDim [[buffer(9)]],
    constant uint32_t& kvWidth [[buffer(10)]],
    constant uint32_t& keyRows [[buffer(11)]],
    constant uint32_t& windowStart [[buffer(12)]],
    constant uint32_t& position [[buffer(13)]],
    constant uint32_t& dRel [[buffer(14)]],
    constant uint32_t& extent [[buffer(15)]],
    constant uint32_t& chunk [[buffer(16)]],
    constant uint32_t& splits [[buffer(17)]],
    constant uint32_t& kvHeads [[buffer(18)]],
    device float* scoreDump [[buffer(19)]],
    constant bool& dumpsScores [[buffer(20)]],
    constant uint32_t& ringSlot [[buffer(21)]],
    constant uint32_t& ringSlots [[buffer(22)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    if (groups != 3) { return; }
    uint kvHead = group % kvHeads;
    uint split = group / kvHeads;
    if (kvHead >= kvHeads || split >= splits) { return; }
    uint firstRow = split * chunk;
    if (firstRow >= keyRows) { return; }
    uint lastRow = min(firstRow + chunk, keyRows);
    uint head0 = kvHead * 3;
    uint64_t column = (uint64_t)kvHead * headDim;
    uint count = lastRow - firstRow;
    float scaling = rsqrt((float)headDim);
    // Shared[0..31] is the reduction staging; the three score rows follow it,
    // one `chunk`-long row per head of the group.
    threadgroup float* scratch = shared;
    threadgroup float* scores = shared + 32;

    device const float* q0 = query + ((uint64_t)head0 * headDim);
    device const float* q1 = q0 + headDim;
    device const float* q2 = q1 + headDim;
    device const float* rel0 = relative + ((uint64_t)head0 * dRel);
    device const float* rel1 = rel0 + dRel;
    device const float* rel2 = rel1 + dRel;

    // The sink joins split 0's max and denominator, exactly as in the per-head
    // kernel, so it enters the softmax once.
    float max0 = split == 0 ? sinkLogits[head0] : -INFINITY;
    float max1 = split == 0 ? sinkLogits[head0 + 1] : -INFINITY;
    float max2 = split == 0 ? sinkLogits[head0 + 2] : -INFINITY;

    uint slot = (ringSlots > 0 && ringSlot + firstRow >= ringSlots)
        ? (ringSlot + firstRow) % ringSlots : ringSlot + firstRow;
    for (uint row = firstRow; row < lastRow; row++) {
        device const float* key = keys + ((uint64_t)slot * kvWidth) + column;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
        for (uint d = tid; d < headDim; d += tgSize) {
            float k = key[d];
            d0 += q0[d] * k;
            d1 += q1[d] * k;
            d2 += q2[d] * k;
        }
        float3 dots = threadgroup_reduce_sum3(float3(d0, d1, d2), scratch, tid, tgSize);
        int distance = (int)position - (int)(windowStart + row);
        float bias0 = 0.0f, bias1 = 0.0f, bias2 = 0.0f;
        if (distance >= 0 && distance < (int)extent) {
            for (uint r = 0; r < dRel; r++) {
                float b = bank[r * extent + (uint)distance];
                bias0 += rel0[r] * b;
                bias1 += rel1[r] * b;
                bias2 += rel2[r] * b;
            }
        }
        float s0 = dots.x * scaling + bias0;
        float s1 = dots.y * scaling + bias1;
        float s2 = dots.z * scaling + bias2;
        uint index = row - firstRow;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            scores[index] = s0;
            scores[chunk + index] = s1;
            scores[2 * chunk + index] = s2;
            // The dump stays the first head's, i.e. what the per-head kernel
            // fills when it runs head 0.
            if (dumpsScores && kvHead == 0) { scoreDump[row] = s0; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        max0 = max(max0, s0);
        max1 = max(max1, s1);
        max2 = max(max2, s2);
        slot = (ringSlots > 0 && slot + 1 == ringSlots) ? 0 : slot + 1;
    }

    float den0 = split == 0 ? exp(sinkLogits[head0] - max0) : 0.0f;
    float den1 = split == 0 ? exp(sinkLogits[head0 + 1] - max1) : 0.0f;
    float den2 = split == 0 ? exp(sinkLogits[head0 + 2] - max2) : 0.0f;
    for (uint index = 0; index < count; index++) {
        den0 += exp(scores[index] - max0);
        den1 += exp(scores[chunk + index] - max1);
        den2 += exp(scores[2 * chunk + index] - max2);
    }

    uint stride = headDim + 2;
    device float* p0 = partials + ((uint64_t)split * heads + head0) * stride;
    device float* p1 = p0 + stride;
    device float* p2 = p1 + stride;
    for (uint d = tid; d < headDim; d += tgSize) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        uint row = firstRow;
        uint s = (ringSlots > 0 && ringSlot + firstRow >= ringSlots)
            ? (ringSlot + firstRow) % ringSlots : ringSlot + firstRow;
        // One value load feeds three heads' folds, which is the point of the
        // grouping: the fold's traffic is a third of the per-head kernel's.
        for (; row + 4 <= lastRow; row += 4) {
            uint t0 = s; s = (ringSlots > 0 && s + 1 == ringSlots) ? 0 : s + 1;
            uint t1 = s; s = (ringSlots > 0 && s + 1 == ringSlots) ? 0 : s + 1;
            uint t2 = s; s = (ringSlots > 0 && s + 1 == ringSlots) ? 0 : s + 1;
            uint t3 = s; s = (ringSlots > 0 && s + 1 == ringSlots) ? 0 : s + 1;
            uint index = row - firstRow;
            float v0 = values[(uint64_t)t0 * kvWidth + column + d];
            float v1 = values[(uint64_t)t1 * kvWidth + column + d];
            float v2 = values[(uint64_t)t2 * kvWidth + column + d];
            float v3 = values[(uint64_t)t3 * kvWidth + column + d];
            float w0 = exp(scores[index] - max0);
            float w1 = exp(scores[chunk + index] - max1);
            float w2 = exp(scores[2 * chunk + index] - max2);
            a0 += w0 * v0; b0 += w1 * v0; c0 += w2 * v0;
            w0 = exp(scores[index + 1] - max0);
            w1 = exp(scores[chunk + index + 1] - max1);
            w2 = exp(scores[2 * chunk + index + 1] - max2);
            a1 += w0 * v1; b1 += w1 * v1; c1 += w2 * v1;
            w0 = exp(scores[index + 2] - max0);
            w1 = exp(scores[chunk + index + 2] - max1);
            w2 = exp(scores[2 * chunk + index + 2] - max2);
            a2 += w0 * v2; b2 += w1 * v2; c2 += w2 * v2;
            w0 = exp(scores[index + 3] - max0);
            w1 = exp(scores[chunk + index + 3] - max1);
            w2 = exp(scores[2 * chunk + index + 3] - max2);
            a3 += w0 * v3; b3 += w1 * v3; c3 += w2 * v3;
        }
        for (; row < lastRow; row++) {
            uint index = row - firstRow;
            float v = values[(uint64_t)s * kvWidth + column + d];
            a0 += exp(scores[index] - max0) * v;
            b0 += exp(scores[chunk + index] - max1) * v;
            c0 += exp(scores[2 * chunk + index] - max2) * v;
            s = (ringSlots > 0 && s + 1 == ringSlots) ? 0 : s + 1;
        }
        p0[2 + d] = (a0 + a1) + (a2 + a3);
        p1[2 + d] = (b0 + b1) + (b2 + b3);
        p2[2 + d] = (c0 + c1) + (c2 + c3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        p0[0] = max0;
        p0[1] = den0;
        p1[0] = max1;
        p1[1] = den1;
        p2[0] = max2;
        p2[1] = den2;
    }
}

// `inkling_attention_split_f32` over the INT8 cache: the same split, the same
// sink placement and the same four-chain fold, with each row read as a signed
// byte times its per-(row, KV head) scale -- the storage form's only difference
// from the FP32 twin, exactly as `inkling_attention_int8_f32` is to
// `inkling_attention_f32`.
kernel void inkling_attention_split_int8_f32(
    device const float* query [[buffer(0)]],
    device const char* keys [[buffer(1)]],
    device const char* values [[buffer(2)]],
    device const half* keyScales [[buffer(3)]],
    device const half* valueScales [[buffer(4)]],
    device const float* relative [[buffer(5)]],
    device const float* bank [[buffer(6)]],
    device const float* sinkLogits [[buffer(7)]],
    device float* partials [[buffer(8)]],
    constant uint32_t& heads [[buffer(9)]],
    constant uint32_t& groups [[buffer(10)]],
    constant uint32_t& headDim [[buffer(11)]],
    constant uint32_t& kvWidth [[buffer(12)]],
    constant uint32_t& keyRows [[buffer(13)]],
    constant uint32_t& windowStart [[buffer(14)]],
    constant uint32_t& position [[buffer(15)]],
    constant uint32_t& dRel [[buffer(16)]],
    constant uint32_t& extent [[buffer(17)]],
    constant uint32_t& chunk [[buffer(18)]],
    constant uint32_t& splits [[buffer(19)]],
    device float* scoreDump [[buffer(20)]],
    constant bool& dumpsScores [[buffer(21)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    uint head = group % heads;
    uint split = group / heads;
    if (head >= heads || split >= splits || groups == 0) { return; }
    uint firstRow = split * chunk;
    if (firstRow >= keyRows) { return; }
    uint lastRow = min(firstRow + chunk, keyRows);
    uint kvHeads = heads / groups;
    uint kvHead = head / groups;
    device const float* q = query + ((uint64_t)head * headDim);
    device const float* rel = relative + ((uint64_t)head * dRel);
    device float* mine = partials + ((uint64_t)split * heads + head) * (headDim + 2);
    float scaling = rsqrt((float)headDim);
    threadgroup float* scores = shared + 32;

    float localMax = split == 0 ? sinkLogits[head] : -INFINITY;
    for (uint row = firstRow; row < lastRow; row++) {
        // 64-bit: a long context times the KV width passes 2^32, and this
        // product is the row's byte-independent element offset into the cache.
        uint64_t keyBase = (uint64_t)row * kvWidth + (uint64_t)kvHead * headDim;
        float currentScale = float(keyScales[(uint64_t)row * kvHeads + kvHead]);
        float localDot = 0.0f;
        for (uint d = tid; d < headDim; d += tgSize) {
            localDot += q[d] * (float(keys[keyBase + d]) * currentScale);
        }
        float dot = threadgroup_reduce_sum(localDot, shared, tid, tgSize);
        int distance = (int)position - (int)(windowStart + row);
        float bias = 0.0f;
        if (distance >= 0 && distance < (int)extent) {
            for (uint r = 0; r < dRel; r++) { bias += rel[r] * bank[r * extent + (uint)distance]; }
        }
        float score = dot * scaling + bias;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) { scores[row - firstRow] = score; }
        if (dumpsScores && head == 0 && tid == 0) { scoreDump[row] = score; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        localMax = max(localMax, score);
    }

    float denominator = split == 0 ? exp(sinkLogits[head] - localMax) : 0.0f;
    for (uint row = firstRow; row < lastRow; row++) {
        denominator += exp(scores[row - firstRow] - localMax);
    }

    uint64_t column = (uint64_t)kvHead * headDim;
    for (uint d = tid; d < headDim; d += tgSize) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint row = firstRow;
        for (; row + 4 <= lastRow; row += 4) {
            float w0 = exp(scores[row - firstRow] - localMax)
                * float(valueScales[(uint64_t)row * kvHeads + kvHead]);
            float w1 = exp(scores[row + 1 - firstRow] - localMax)
                * float(valueScales[(uint64_t)(row + 1) * kvHeads + kvHead]);
            float w2 = exp(scores[row + 2 - firstRow] - localMax)
                * float(valueScales[(uint64_t)(row + 2) * kvHeads + kvHead]);
            float w3 = exp(scores[row + 3 - firstRow] - localMax)
                * float(valueScales[(uint64_t)(row + 3) * kvHeads + kvHead]);
            a0 += w0 * float(values[(uint64_t)row * kvWidth + column + d]);
            a1 += w1 * float(values[(uint64_t)(row + 1) * kvWidth + column + d]);
            a2 += w2 * float(values[(uint64_t)(row + 2) * kvWidth + column + d]);
            a3 += w3 * float(values[(uint64_t)(row + 3) * kvWidth + column + d]);
        }
        for (; row < lastRow; row++) {
            float weight = exp(scores[row - firstRow] - localMax)
                * float(valueScales[(uint64_t)row * kvHeads + kvHead]);
            a0 += weight * float(values[(uint64_t)row * kvWidth + column + d]);
        }
        mine[2 + d] = (a0 + a1) + (a2 + a3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        mine[0] = localMax;
        mine[1] = denominator;
    }
}

// One position's convolved K and V rows into an INT8 ring's slot, on the
// DEVICE.
//
// The host rule (`Inkling2KVQuantization`) and `store_kv_cache_fp8` write the
// same bytes; this is the third writer of that contract, and it exists because
// a ring cannot be filled by a blit: the row that arrives from the convolution
// is FP32 and the ring holds a signed byte plus a per-head factor. Reading the
// FP32 row back to the host to quantize it would cost exactly the copy the ring
// removes, so the store is a dispatch encoded into the same command buffer
// between the convolution and the attention that reads the slot.
//
// One threadgroup a KV HEAD, both directions: `threadgroup_reduce_max` is a
// broadcast, so every lane has the factor the stores divide by and no thread
// re-reads the row. The scale lands in the ring's per-SLOT region
// (`slot * heads + head`), which is the same (token, KV head) contract the
// staged form writes at `row * heads + head` -- staging is chronological, a ring
// is not.
kernel void inkling_kv_store_int8_f32(
    device const float* key [[buffer(0)]],
    device const float* value [[buffer(1)]],
    device char* storedKeys [[buffer(2)]],
    device char* storedValues [[buffer(3)]],
    device half* keyScales [[buffer(4)]],
    device half* valueScales [[buffer(5)]],
    constant uint32_t& kvWidth [[buffer(6)]],
    constant uint32_t& heads [[buffer(7)]],
    constant uint32_t& slot [[buffer(8)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    if (heads == 0 || group >= heads) { return; }
    uint headDim = kvWidth / heads;
    if (headDim == 0) { return; }
    uint base = group * headDim;
    // The elements this head owns, as a COUNT, and the LAST head absorbs the
    // remainder when the width is not a whole multiple of `heads`. That is the
    // host writer's span (`head == headCount - 1 ? ringWidth : ...`) and the
    // span the reader maps a trailing element into
    // (`min(index / headWidth, factor - 1)`). Stopping every head at `headDim`
    // instead left the tail bytes unwritten while the reader still
    // dequantized them against the last head's scale -- zeros against a scale,
    // i.e. a silently wrong row. `d` indexes the head's own slice, not the row.
    uint count = group == heads - 1 ? kvWidth - base : headDim;
    uint64_t rowBase = (uint64_t)slot * kvWidth;

    float keyPeak = 0.0f;
    for (uint d = tid; d < count; d += tgSize) { keyPeak = max(keyPeak, fabs(key[base + d])); }
    float keyFactor = max(threadgroup_reduce_max(keyPeak, shared, tid, tgSize), 1e-7f) / 127.0f;
    float keyInverse = 1.0f / keyFactor;
    for (uint d = tid; d < count; d += tgSize) {
        float scaled = round(key[base + d] * keyInverse);
        storedKeys[rowBase + base + d] = (char)clamp(scaled, -127.0f, 127.0f);
    }

    float valuePeak = 0.0f;
    for (uint d = tid; d < count; d += tgSize) { valuePeak = max(valuePeak, fabs(value[base + d])); }
    float valueFactor = max(threadgroup_reduce_max(valuePeak, shared, tid, tgSize), 1e-7f) / 127.0f;
    float valueInverse = 1.0f / valueFactor;
    for (uint d = tid; d < count; d += tgSize) {
        float scaled = round(value[base + d] * valueInverse);
        storedValues[rowBase + base + d] = (char)clamp(scaled, -127.0f, 127.0f);
    }

    if (tid == 0) {
        keyScales[(uint64_t)slot * heads + group] = half(keyFactor);
        valueScales[(uint64_t)slot * heads + group] = half(valueFactor);
    }
}

// `inkling_attention_split_quad_lanes_f32` over an INT8 RING: the same split,
// the same four rows a pass, the same lane-owned bias and the same score
// association, with each row read as a signed byte times its per-(slot, KV
// head) scale.
//
// It is a separate kernel from `inkling_attention_split_int8_f32` rather than a
// parametrised form of it, for the reason slice 78 measured: that one has no
// four-row pass and gives every lane the same sequential bias chain, so a
// ring-addressed version of it would still lose to the FP32 kernel it is meant
// to match. This one is the FP32 quad-lanes twin line for line, which is what
// makes an INT8-versus-FP32 walk a comparison of the STORE and not of two
// different schedules.
//
// The scale index is per SLOT: a windowed visit drops rows by advancing its
// head, so slot is the only address a row keeps. `ringSlots == 0` means "row i
// is row i", the form a caller with a chronological buffer gets.
kernel void inkling_attention_split_quad_lanes_int8_f32(
    device const float* query [[buffer(0)]],
    device const char* keys [[buffer(1)]],
    device const char* values [[buffer(2)]],
    device const half* keyScales [[buffer(3)]],
    device const half* valueScales [[buffer(4)]],
    device const float* relative [[buffer(5)]],
    device const float* bank [[buffer(6)]],
    device const float* sinkLogits [[buffer(7)]],
    device float* partials [[buffer(8)]],
    constant uint32_t& heads [[buffer(9)]],
    constant uint32_t& groups [[buffer(10)]],
    constant uint32_t& headDim [[buffer(11)]],
    constant uint32_t& kvWidth [[buffer(12)]],
    constant uint32_t& keyRows [[buffer(13)]],
    constant uint32_t& windowStart [[buffer(14)]],
    constant uint32_t& position [[buffer(15)]],
    constant uint32_t& dRel [[buffer(16)]],
    constant uint32_t& extent [[buffer(17)]],
    constant uint32_t& chunk [[buffer(18)]],
    constant uint32_t& splits [[buffer(19)]],
    device float* scoreDump [[buffer(20)]],
    constant bool& dumpsScores [[buffer(21)]],
    constant uint32_t& ringSlot [[buffer(22)]],
    constant uint32_t& ringSlots [[buffer(23)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    uint head = group % heads;
    uint split = group / heads;
    if (head >= heads || split >= splits || groups == 0) { return; }
    uint kvHeads = heads / groups;
    if (kvHeads == 0) { return; }
    uint firstRow = split * chunk;
    if (firstRow >= keyRows) { return; }
    uint lastRow = min(firstRow + chunk, keyRows);
    uint kvHead = head / groups;
    device const float* q = query + ((uint64_t)head * headDim);
    device const float* rel = relative + ((uint64_t)head * dRel);
    device float* mine = partials + ((uint64_t)split * heads + head) * (headDim + 2);
    float scaling = rsqrt((float)headDim);
    threadgroup float* scores = shared + 32;
    bool singleWarp = tgSize == 32;

    float localMax = split == 0 ? sinkLogits[head] : -INFINITY;
    uint slot = (ringSlots > 0 && ringSlot + firstRow >= ringSlots)
        ? (ringSlot + firstRow) % ringSlots : ringSlot + firstRow;
    uint row = firstRow;
    for (; row + 4 <= lastRow; row += 4) {
        uint slot0 = slot;
        uint slot1 = (ringSlots > 0 && slot0 + 1 == ringSlots) ? 0 : slot0 + 1;
        uint slot2 = (ringSlots > 0 && slot1 + 1 == ringSlots) ? 0 : slot1 + 1;
        uint slot3 = (ringSlots > 0 && slot2 + 1 == ringSlots) ? 0 : slot2 + 1;
        slot = (ringSlots > 0 && slot3 + 1 == ringSlots) ? 0 : slot3 + 1;
        device const char* key0 = keys + ((uint64_t)slot0 * kvWidth) + ((uint64_t)kvHead * headDim);
        device const char* key1 = keys + ((uint64_t)slot1 * kvWidth) + ((uint64_t)kvHead * headDim);
        device const char* key2 = keys + ((uint64_t)slot2 * kvWidth) + ((uint64_t)kvHead * headDim);
        device const char* key3 = keys + ((uint64_t)slot3 * kvWidth) + ((uint64_t)kvHead * headDim);
        float scale0 = float(keyScales[(uint64_t)slot0 * kvHeads + kvHead]);
        float scale1 = float(keyScales[(uint64_t)slot1 * kvHeads + kvHead]);
        float scale2 = float(keyScales[(uint64_t)slot2 * kvHeads + kvHead]);
        float scale3 = float(keyScales[(uint64_t)slot3 * kvHeads + kvHead]);
        float local0 = 0.0f, local1 = 0.0f, local2 = 0.0f, local3 = 0.0f;
        for (uint d = tid; d < headDim; d += tgSize) {
            local0 += q[d] * (float(key0[d]) * scale0);
            local1 += q[d] * (float(key1[d]) * scale1);
            local2 += q[d] * (float(key2[d]) * scale2);
            local3 += q[d] * (float(key3[d]) * scale3);
        }
        float dot0, dot1, dot2, dot3;
        if (singleWarp) {
            dot0 = simd_sum(local0);
            dot1 = simd_sum(local1);
            dot2 = simd_sum(local2);
            dot3 = simd_sum(local3);
        } else {
            dot0 = threadgroup_reduce_sum(local0, shared, tid, tgSize);
            dot1 = threadgroup_reduce_sum(local1, shared, tid, tgSize);
            dot2 = threadgroup_reduce_sum(local2, shared, tid, tgSize);
            dot3 = threadgroup_reduce_sum(local3, shared, tid, tgSize);
        }
        int distance0 = (int)position - (int)(windowStart + row);
        float bias0 = relative_bias_lanes(rel, bank, distance0, dRel, extent, tid, singleWarp);
        float bias1 = relative_bias_lanes(rel, bank, distance0 - 1, dRel, extent, tid, singleWarp);
        float bias2 = relative_bias_lanes(rel, bank, distance0 - 2, dRel, extent, tid, singleWarp);
        float bias3 = relative_bias_lanes(rel, bank, distance0 - 3, dRel, extent, tid, singleWarp);
        float score0 = dot0 * scaling + bias0;
        float score1 = dot1 * scaling + bias1;
        float score2 = dot2 * scaling + bias2;
        float score3 = dot3 * scaling + bias3;
        if (tid == 0) {
            scores[row - firstRow] = score0;
            scores[row + 1 - firstRow] = score1;
            scores[row + 2 - firstRow] = score2;
            scores[row + 3 - firstRow] = score3;
            if (dumpsScores && head == 0) {
                scoreDump[row] = score0;
                scoreDump[row + 1] = score1;
                scoreDump[row + 2] = score2;
                scoreDump[row + 3] = score3;
            }
        }
        localMax = max(max(localMax, max(score0, score1)), max(score2, score3));
    }
    // The rows a quad pass could not fill take the single-row path, exactly as
    // the FP32 twin does: without it the tail slots keep whatever the buffer
    // held, which reads as a finite wrong answer at a 5-row chunk.
    for (; row < lastRow; row++) {
        device const char* key = keys + ((uint64_t)slot * kvWidth) + ((uint64_t)kvHead * headDim);
        float currentScale = float(keyScales[(uint64_t)slot * kvHeads + kvHead]);
        float localDot = 0.0f;
        for (uint d = tid; d < headDim; d += tgSize) {
            localDot += q[d] * (float(key[d]) * currentScale);
        }
        float dot = singleWarp
            ? simd_sum(localDot)
            : threadgroup_reduce_sum(localDot, shared, tid, tgSize);
        int distance = (int)position - (int)(windowStart + row);
        float bias = relative_bias_lanes(rel, bank, distance, dRel, extent, tid, singleWarp);
        float score = dot * scaling + bias;
        if (tid == 0) {
            scores[row - firstRow] = score;
            if (dumpsScores && head == 0) { scoreDump[row] = score; }
        }
        localMax = max(localMax, score);
        slot = (ringSlots > 0 && slot + 1 == ringSlots) ? 0 : slot + 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rowCount = lastRow - firstRow;
    for (uint index = tid; index < rowCount; index += tgSize) {
        scores[index] = exp(scores[index] - localMax);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float denominator = split == 0 ? exp(sinkLogits[head] - localMax) : 0.0f;
    for (uint row = firstRow; row < lastRow; row++) {
        denominator += scores[row - firstRow];
    }

    uint64_t column = (uint64_t)kvHead * headDim;
    for (uint d = tid; d < headDim; d += tgSize) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        uint row = firstRow;
        slot = (ringSlots > 0 && ringSlot + firstRow >= ringSlots)
            ? (ringSlot + firstRow) % ringSlots : ringSlot + firstRow;
        for (; row + 4 <= lastRow; row += 4) {
            uint s0 = slot;
            slot = (ringSlots > 0 && s0 + 1 == ringSlots) ? 0 : s0 + 1;
            uint s1 = slot;
            slot = (ringSlots > 0 && s1 + 1 == ringSlots) ? 0 : s1 + 1;
            uint s2 = slot;
            slot = (ringSlots > 0 && s2 + 1 == ringSlots) ? 0 : s2 + 1;
            uint s3 = slot;
            slot = (ringSlots > 0 && s3 + 1 == ringSlots) ? 0 : s3 + 1;
            float w0 = scores[row - firstRow] * float(valueScales[(uint64_t)s0 * kvHeads + kvHead]);
            float w1 = scores[row + 1 - firstRow] * float(valueScales[(uint64_t)s1 * kvHeads + kvHead]);
            float w2 = scores[row + 2 - firstRow] * float(valueScales[(uint64_t)s2 * kvHeads + kvHead]);
            float w3 = scores[row + 3 - firstRow] * float(valueScales[(uint64_t)s3 * kvHeads + kvHead]);
            a0 += w0 * float(values[(uint64_t)s0 * kvWidth + column + d]);
            a1 += w1 * float(values[(uint64_t)s1 * kvWidth + column + d]);
            a2 += w2 * float(values[(uint64_t)s2 * kvWidth + column + d]);
            a3 += w3 * float(values[(uint64_t)s3 * kvWidth + column + d]);
        }
        for (; row < lastRow; row++) {
            float weight = scores[row - firstRow]
                * float(valueScales[(uint64_t)slot * kvHeads + kvHead]);
            a0 += weight * float(values[(uint64_t)slot * kvWidth + column + d]);
            slot = (ringSlots > 0 && slot + 1 == ringSlots) ? 0 : slot + 1;
        }
        mine[2 + d] = (a0 + a1) + (a2 + a3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        mine[0] = localMax;
        mine[1] = denominator;
    }
}

// The splits of one head, rescaled by the largest local max and divided by the
// rescaled denominator. The sink is already inside split 0's denominator, so
// nothing is added here.
kernel void inkling_attention_split_combine_f32(
    device const float* partials [[buffer(0)]],
    device float* outVector [[buffer(1)]],
    constant uint32_t& heads [[buffer(2)]],
    constant uint32_t& headDim [[buffer(3)]],
    constant uint32_t& splits [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint head [[threadgroup_position_in_grid]]
) {
    if (head >= heads) { return; }
    uint stride = headDim + 2;
    float maximum = -INFINITY;
    for (uint split = 0; split < splits; split++) {
        maximum = max(maximum, partials[((uint64_t)split * heads + head) * stride]);
    }
    device float* out = outVector + ((uint64_t)head * headDim);
    if (!isfinite(maximum)) {
        for (uint d = tid; d < headDim; d += tgSize) { out[d] = 0.0f; }
        return;
    }
    float denominator = 0.0f;
    for (uint split = 0; split < splits; split++) {
        device const float* mine = partials + ((uint64_t)split * heads + head) * stride;
        denominator += exp(mine[0] - maximum) * mine[1];
    }
    for (uint d = tid; d < headDim; d += tgSize) {
        float numerator = 0.0f;
        for (uint split = 0; split < splits; split++) {
            device const float* mine = partials + ((uint64_t)split * heads + head) * stride;
            numerator += exp(mine[0] - maximum) * mine[2 + d];
        }
        out[d] = numerator / denominator;
    }
}

// E2M1 (FP4) decode of one nibble, and BF16 rounding, both matching
// Inkling2Element.decodeE2M1 / roundToBF16 exactly -- the host rule the expert
// kernel is checked against rounds each dequantized product to BF16 before it
// meets the activation, because Transformers dequantizes to BF16.
inline float inkling_e2m1(uint nibble) {
    uint code = nibble & 0xF;
    float sign = (code & 0x8) != 0 ? -1.0f : 1.0f;
    uint exponent = (code >> 1) & 0x3;
    uint mantissa = code & 0x1;
    float magnitude;
    if (exponent == 0) {
        magnitude = (float)mantissa * 0.5f;
    } else {
        magnitude = (1.0f + (float)mantissa * 0.5f) * exp2((float)(exponent - 1));
    }
    return sign * magnitude;
}

inline float inkling_round_bf16(float value) {
    if (!isfinite(value)) { return value; }
    uint bits = as_type<uint>(value);
    uint lsb = (bits >> 16) & 1;
    bits += 0x7FFF + lsb;
    bits &= 0xFFFF0000;
    return as_type<float>(bits);
}

inline float inkling_e4m3(uint byte) {
    float sign = (byte & 0x80) != 0 ? -1.0f : 1.0f;
    uint exponent = (byte >> 3) & 0xF;
    uint mantissa = byte & 0x7;
    if (exponent == 0xF && mantissa == 0x7) { return NAN; }
    float magnitude;
    if (exponent == 0) {
        magnitude = (float)mantissa * exp2(-9.0f);
    } else {
        magnitude = (1.0f + (float)mantissa / 8.0f) * exp2((float)exponent - 7.0f);
    }
    return sign * magnitude;
}

// One routed expert's addressing, resolved ON THE DEVICE.
//
// A mixture's eight slots are data-dependent: they come from the router's top-k,
// which is a device value, so a host that wants to bind them has to stop the
// queue and read them back -- one of the two commits a visit used to pay, and
// the one this entry removes. The slot and the two outer scales are properties
// of the EXPERT, not of the route, so the host writes ONE table per layer; a
// dispatch gathers eight entries out of it by the router's own indices, and the
// expert kernels read their entry instead of taking a constant.
//
// `slot` is an arena INDEX rather than a byte offset so the value stays small: a
// kernel multiplies it by the stride it is given, in 64-bit, which is exact.
//
// The plan kernels below are SEPARATE instantiations of the same bodies the mmap
// path runs, not new arithmetic: a caller that has no plan keeps the constant
// form it always had, and the two forms cannot drift.
struct InklingRouteEntry {
    uint slot;
    float outerGateUp;
    float outerDown;
    float weight;
};

// Gathers one visit's plan: each routed expert's table entry, plus the weight
// this route folds it in with.
kernel void inkling_route_plan_f32(
    device const uint* indices [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device const InklingRouteEntry* table [[buffer(2)]],
    constant uint32_t& topK [[buffer(3)]],
    device InklingRouteEntry* plan [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= topK) { return; }
    // `indices` comes from the router's top-k, which already folds a failed
    // round to expert 0; guard it again here because this kernel DEREFERENCES
    // it, and one stray sentinel would read an entry past the table.
    uint index = indices[gid];
    if (index == 0xFFFFFFFFu) { index = 0u; }
    InklingRouteEntry entry = table[index];
    entry.weight = weights[gid];
    plan[gid] = entry;
}

// One output row of an expert projection: `sum_c bf16(dequant(w[c]) * scale) *
// x[c]`, block-scaled. One threadgroup per output row; the lanes split the
// columns.
//
// `layoutIsNVFP4` selects the packing (two values per byte, 16-value blocks)
// against MXFP8 (one byte per value, 32-value blocks with E8M0 scales). The
// outer scale (`amax / denominator`) is folded into the block scale for NVFP4,
// exactly as the host does.
// Declared here because this kernel decodes an E8M0 scale as well; the
// definition is beside its bit-pattern siblings below.
inline float inkling_e8m0_bits(uint byte);
kernel void inkling_expert_row_f32(
    device const uchar* weight [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const float* input [[buffer(2)]],
    device float* outVector [[buffer(3)]],
    constant uint32_t& logicalColumns [[buffer(4)]],
    constant uint32_t& weightRowStride [[buffer(5)]],
    constant uint32_t& scaleRowStride [[buffer(6)]],
    constant uint32_t& blockSize [[buffer(7)]],
    constant bool& layoutIsNVFP4 [[buffer(8)]],
    constant float& outerScale [[buffer(9)]],
    // A fused expert bank is one tensor per layer, so an expert's rows start
    // partway into it -- and a tensor's byte offset inside a shard is not
    // buffer-aligned, so it travels as a constant rather than a bind offset.
    constant uint64_t& weightOffset [[buffer(10)]],
    constant uint64_t& scaleOffset [[buffer(11)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    uint64_t weightBase = weightOffset + (uint64_t)row * weightRowStride;
    uint64_t scaleBase = scaleOffset + (uint64_t)row * scaleRowStride;
    float localSum = 0.0f;
    for (uint column = tid; column < logicalColumns; column += tgSize) {
        uint block = column / blockSize;
        float scale = layoutIsNVFP4 ? inkling_e4m3(scales[scaleBase + block]) * outerScale
                                    : inkling_e8m0_bits(scales[scaleBase + block]);
        float value;
        if (layoutIsNVFP4) {
            uchar byte = weight[weightBase + column / 2];
            uint nibble = column % 2 == 0 ? (byte & 0xF) : (byte >> 4);
            value = inkling_e2m1(nibble) * scale;
        } else {
            value = inkling_e4m3(weight[weightBase + column]) * scale;
        }
        localSum += inkling_round_bf16(value) * input[column];
    }
    float total = threadgroup_reduce_sum(localSum, shared, tid, tgSize);
    if (tid == 0) { outVector[row] = total; }
}

// The same two decodes as float BIT PATTERNS, for the kernel below.
//
// `inkling_e4m3` and `inkling_e2m1` build their magnitude out of `exp2` and two
// branches each, and the row kernel calls one of them per COLUMN: a block scale
// is decoded once per value even though a block holds sixteen, and every FP4
// nibble costs a transcendental. Both codes ARE bit patterns -- an E4M3 normal
// is `(1 + m/8) * 2^(e-7)`, whose exponent field is `e + 120` and whose top
// three mantissa bits are `m` -- so the fast form is integer arithmetic plus a
// select for the subnormal/zero blocks. The values are IDENTICAL, not
// approximate: every step is exact in the original too (an integer power of two
// and a k/8 mantissa are representable), which is what lets the row kernel
// below produce the shipped kernel's bytes.
inline float inkling_e4m3_bits(uint byte) {
    // E4M3 has no infinity: exp=15, mant=7 is its only NaN. The original
    // returns NAN for it, and an unchecked bit pattern would return a number.
    if ((byte & 0x7Fu) == 0x7Fu) { return NAN; }
    uint exponent = (byte >> 3) & 0xF;
    uint mantissa = byte & 0x7;
    float magnitude = exponent == 0
        ? (float)mantissa * 0.001953125f                       // m * 2^-9
        : as_type<float>(((exponent + 120u) << 23) | (mantissa << 20));
    return (byte & 0x80u) != 0 ? -magnitude : magnitude;
}

inline float inkling_e2m1_bits(uint nibble) {
    uint code = nibble & 0xF;
    uint exponent = (code >> 1) & 0x3;
    uint mantissa = code & 0x1;
    // The eight magnitudes are 0, .5, 1, 1.5, 2, 3, 4, 6: 0 and .5 are the
    // subnormal block, and the rest are `(1 + m/2) * 2^(e-1)`, whose exponent
    // field is `126 + e` and whose top mantissa bit is `m`.
    uint bits = exponent == 0
        ? (mantissa == 0 ? 0u : 0x3F000000u)
        : (((126u + exponent) << 23) | (mantissa << 22));
    float magnitude = as_type<float>(bits);
    return (code & 0x8u) != 0 ? -magnitude : magnitude;
}

// Slice 72's branch-free form of the SAME sixteen values, and a candidate for
// the shipped decode.
//
// `inkling_e2m1_bits` above is fifteen-odd instructions because it takes two
// compares (the subnormal block, the sign) and three selects. Both are
// avoidable:
//
// - The normal construction is an INTEGER ADD, not a shift-or: `0x3F800000 +
//   ((t - 2) << 22)` lays `1, 1.5, 2, 3, 4, 6` on the consecutive bit patterns
//   0x3F800000..0x40C00000 across the exponent boundary, and for `t` of 0 and 1
//   the add WRAPS into `0.5` and `0.75` on its own, so the two block starts need
//   no separate encoding.
// - The subnormal correction for `t < 2` is exactly `2m - 1` (0.5 -> 0, 0.75 ->
//   0.5), and both cases are exact in FP32. `(int)(t - 2) >> 31` is the mask
//   that says which block it is -- an arithmetic shift of a value already
//   computed, not a compare -- and `mask & 0x3F800000` turns it into the 1.0
//   that scales the FMA.
// - The sign is the top bit of a float's bit pattern, so it is ORed into the
//   magnitude's bits. `-0.0` falls out, which is what `-magnitude` gives too.
//
// Sixteen values over all 16 codes are BIT-identical to `inkling_e2m1_bits`
// (`Inkling2DeviceKernelTests` pins every code, sign and the zero).
inline float inkling_e2m1_folded(uint code) {
    uint t = code & 0x7u;
    int d = (int)t - 2;
    float m = as_type<float>(0x3F800000u + (((uint)d << 22) & 0xFFC00000u));
    float g = as_type<float>(((uint)(d >> 31)) & 0x3F800000u);
    float v = fma(g, m - 1.0f, m);
    return as_type<float>(as_type<uint>(v) | ((code & 0x8u) << 28));
}

// An E8M0 block scale, which is already an exponent: `byte << 23` is the bit
// pattern of that exponent. ZERO is the byte this port gives a different
// meaning to, and it is 0.0, not `exp2(-127)`.
//
// `Inkling2ProjectionQuantization.scaleByte` answers 0 for a block whose maximum
// cannot be carried (a subnormal magnitude: the exponent would fall below the
// format's floor), which is its way of saying "this block contributes nothing".
// The host's `scale(for:)` reads that back as 0.0 and this decode did not, so
// the two backends disagreed on exactly those blocks: real numbers on the host,
// a nonzero projection on the device. `as_type<float>(0u << 23)` is +0.0, which
// is why the shift form used elsewhere in this file is already correct; this
// helper now is too.
inline float inkling_e8m0_bits(uint byte) {
    return as_type<float>(byte << 23);
}

// `inkling_expert_row_f32` with the decodes above and nothing else moved: the
// column-to-lane map, the accumulation order and the tree reduction are the
// shipped kernel's, so its output is bit-identical and no downstream bar moves.
//
// It is the CONTROL for the measurement below, not a dispatch: it isolates what
// the decodes cost (a scale per column is 16x the work its block needs) from
// what the load pattern costs. Slice 35 measured it at 3.05 ms per mixture
// against the row kernel's 3.30, so the decode was 8% and the loads were the
// rest -- which is why the shipped kernel is the block form, not this one.
kernel void inkling_expert_row_bits_f32(
    device const uchar* weight [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const float* input [[buffer(2)]],
    device float* outVector [[buffer(3)]],
    constant uint32_t& logicalColumns [[buffer(4)]],
    constant uint32_t& weightRowStride [[buffer(5)]],
    constant uint32_t& scaleRowStride [[buffer(6)]],
    constant uint32_t& blockSize [[buffer(7)]],
    constant bool& layoutIsNVFP4 [[buffer(8)]],
    constant float& outerScale [[buffer(9)]],
    constant uint64_t& weightOffset [[buffer(10)]],
    constant uint64_t& scaleOffset [[buffer(11)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    uint64_t weightBase = weightOffset + (uint64_t)row * weightRowStride;
    uint64_t scaleBase = scaleOffset + (uint64_t)row * scaleRowStride;
    float localSum = 0.0f;
    for (uint column = tid; column < logicalColumns; column += tgSize) {
        uint block = column / blockSize;
        uint scaleByte = scales[scaleBase + block];
        float scale = layoutIsNVFP4 ? inkling_e4m3_bits(scaleByte) * outerScale
                                    : inkling_e8m0_bits(scaleByte);
        float value;
        if (layoutIsNVFP4) {
            uchar byte = weight[weightBase + column / 2];
            value = inkling_e2m1_bits((column & 1u) == 0 ? (byte & 0xF) : (byte >> 4)) * scale;
        } else {
            value = inkling_e4m3_bits(weight[weightBase + column]) * scale;
        }
        localSum += inkling_round_bf16(value) * input[column];
    }
    float total = threadgroup_reduce_sum(localSum, shared, tid, tgSize);
    if (tid == 0) { outVector[row] = total; }
}

// One threadgroup per row, but a LANE OWNS WHOLE BLOCKS: sixteen values
// (NVFP4, eight packed bytes) or thirty-two (MXFP8) per iteration, so one
// scale decode, one packed weight load and four vector loads of the activation
// pay for a whole block.
//
// Slice 35 measured the two kernels above at the LOAD-ISSUE limit, not the
// memory system's: per output row each lane issues 36 weight loads, 36 scale
// loads and 36 activation loads for 36 multiply-adds, and a mixture issues
// 255M of them in 3.3 ms (~76 G loads/s, which is what the GPU can issue at
// all). It also re-reads the activation row once per output row -- 21 MB of L1
// traffic per projection against the 3 MB of weights. A block per lane turns
// those 108 loads into 6.
//
// The summation ORDER is therefore not the row kernel's: a lane adds a block's
// values in order and blocks round-robin, so this is bounded against the host
// rule rather than bit-exact. Every decode is `inkling_expert_row_bits_f32`'s.
kernel void inkling_expert_row_block_f32(
    device const uchar* weight [[buffer(0)]],
    device const uchar* scales [[buffer(1)]],
    device const float* input [[buffer(2)]],
    device float* outVector [[buffer(3)]],
    constant uint32_t& logicalColumns [[buffer(4)]],
    constant uint32_t& weightRowStride [[buffer(5)]],
    constant uint32_t& scaleRowStride [[buffer(6)]],
    constant uint32_t& blockSize [[buffer(7)]],
    constant bool& layoutIsNVFP4 [[buffer(8)]],
    constant float& outerScale [[buffer(9)]],
    constant uint64_t& weightOffset [[buffer(10)]],
    constant uint64_t& scaleOffset [[buffer(11)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    uint64_t weightBase = weightOffset + (uint64_t)row * weightRowStride;
    uint64_t scaleBase = scaleOffset + (uint64_t)row * scaleRowStride;
    uint blockCount = (logicalColumns + blockSize - 1) / blockSize;
    // A packed load needs the row's first byte 8-byte aligned. The arena's
    // slots and the packing strides are; a shard's tensor offset need not be,
    // so an unaligned row falls back to bytes instead of faulting.
    bool vectorLoads = (weightBase & 7u) == 0;
    float localSum = 0.0f;
    for (uint block = tid; block < blockCount; block += tgSize) {
        uint first = block * blockSize;
        uint scaleByte = scales[scaleBase + block];
        float scale = layoutIsNVFP4 ? inkling_e4m3_bits(scaleByte) * outerScale
                                    : inkling_e8m0_bits(scaleByte);
        device const float* in = input + first;
        if (layoutIsNVFP4 && vectorLoads && blockSize == 16 && first + 16 <= logicalColumns) {
            ulong packed = *((device const ulong*)(weight + weightBase + (first >> 1)));
            #pragma unroll
            for (uint quad = 0; quad < 4; quad++) {
                float4 act = *((device const float4*)(in + 4 * quad));
                uint shift = 16 * quad;
                localSum += inkling_round_bf16(
                    inkling_e2m1_bits((uint)((packed >> shift) & 0xFu)) * scale) * act.x;
                localSum += inkling_round_bf16(
                    inkling_e2m1_bits((uint)((packed >> (shift + 4)) & 0xFu)) * scale) * act.y;
                localSum += inkling_round_bf16(
                    inkling_e2m1_bits((uint)((packed >> (shift + 8)) & 0xFu)) * scale) * act.z;
                localSum += inkling_round_bf16(
                    inkling_e2m1_bits((uint)((packed >> (shift + 12)) & 0xFu)) * scale) * act.w;
            }
        } else if (!layoutIsNVFP4 && vectorLoads && blockSize == 32
                   && first + 32 <= logicalColumns) {
            device const uchar* w = weight + weightBase + first;
            // Eight values per packed load: a 32-value MXFP8 block is four of
            // them, each with two vector loads of the activation.
            #pragma unroll
            for (uint chunk = 0; chunk < 4; chunk++) {
                ulong packed = *((device const ulong*)(w + 8 * chunk));
                float4 act0 = *((device const float4*)(in + 8 * chunk));
                float4 act1 = *((device const float4*)(in + 8 * chunk + 4));
                localSum += inkling_round_bf16(
                    inkling_e4m3_bits((uint)(packed & 0xFFu)) * scale) * act0.x;
                localSum += inkling_round_bf16(
                    inkling_e4m3_bits((uint)((packed >> 8) & 0xFFu)) * scale) * act0.y;
                localSum += inkling_round_bf16(
                    inkling_e4m3_bits((uint)((packed >> 16) & 0xFFu)) * scale) * act0.z;
                localSum += inkling_round_bf16(
                    inkling_e4m3_bits((uint)((packed >> 24) & 0xFFu)) * scale) * act0.w;
                localSum += inkling_round_bf16(
                    inkling_e4m3_bits((uint)((packed >> 32) & 0xFFu)) * scale) * act1.x;
                localSum += inkling_round_bf16(
                    inkling_e4m3_bits((uint)((packed >> 40) & 0xFFu)) * scale) * act1.y;
                localSum += inkling_round_bf16(
                    inkling_e4m3_bits((uint)((packed >> 48) & 0xFFu)) * scale) * act1.z;
                localSum += inkling_round_bf16(
                    inkling_e4m3_bits((uint)((packed >> 56) & 0xFFu)) * scale) * act1.w;
            }
        } else {
            // A partial last block, or a row a packed load cannot address.
            uint extent = min(blockSize, logicalColumns - first);
            if (layoutIsNVFP4) {
                device const uchar* w = weight + weightBase + (first >> 1);
                for (uint k = 0; k < extent; k++) {
                    uchar byte = w[k >> 1];
                    uint nibble = (k & 1u) == 0 ? (byte & 0xF) : (byte >> 4);
                    localSum += inkling_round_bf16(inkling_e2m1_bits(nibble) * scale) * in[k];
                }
            } else {
                device const uchar* w = weight + weightBase + first;
                for (uint k = 0; k < extent; k++) {
                    localSum += inkling_round_bf16(inkling_e4m3_bits(w[k]) * scale) * in[k];
                }
            }
        }
    }
    float total = threadgroup_reduce_sum(localSum, shared, tid, tgSize);
    if (tid == 0) { outVector[row] = total; }
}

// `inkling_expert_row_block_f32` re-reads the activation block once per output
// ROW, which is the other half of the L1 traffic slice 35 named: a projection
// 2,304 rows wide by 2,304 columns reads 21 MB of activations against 3 MB of
// weights, and a mixture does that eight times over.
//
// This kernel gives a threadgroup ROWS output rows instead of one and hoists
// the activation block above the row loop, so the same four `float4` loads pay
// for ROWS weight loads instead of one: six loads per block per row becomes
// `2 + 4 / ROWS`. The columns a lane owns and the order a row's values add in
// are the block kernel's, and the reduction is the same `simd_sum` over the
// same 32 lanes, so a row's output is the block kernel's up to which rows a
// warp happens to hold.
//
// `simd_sum` is warp-scoped, so the threadgroup is ONE warp and ROWS is how
// many rows that warp holds. `rows` travels as a constant because the last
// group is usually partial (2,304 gate/up rows is a multiple of 4, but a
// projection is not a multiple of every width a caller might test).
//
// Slice 37 measured this family at the published slot shape on an eight-expert
// mixture, GPU-timed with the arms interleaved: width 1 is 1.005 ms, two rows
// 1.034, four 1.064, eight 1.077, and every width's output is the width-1
// output to the bit. So activation reuse does NOT pay here, and width 1 is what
// ships -- 0.960 ms against the block kernel's 1.000 for the same sums, because
// it reduces with a bare `simd_sum` instead of `threadgroup_reduce_sum`'s three
// barriers. The wider widths stay as the record of that measurement.
inline float inkling_maybe_round(bool round, float value) {
    return round ? inkling_round_bf16(value) : value;
}

// How the FP4 weight is decoded. 0 is the shipped arithmetic, 1 and 2 are
// slice 70's price ablations (a bit pattern that costs nothing to form, and no
// load at all), and 3 and 4 are slice 71's two LOOKUPS: the same eight
// magnitudes out of a table in device memory, two values per 8-byte load (3) or
// one value per 4-byte load (4). Nothing in production instantiates anything
// but 0 and, once it is measured, 3.
template <uint MODE>
inline float inkling_expert_weight(uint code) {
    if (MODE == 2u) { return 1.0f; }
    if (MODE == 1u) { return as_type<float>((code << 23) | 0x3F800000u); }
    if (MODE == 6u) { return inkling_e2m1_folded(code); }
    return inkling_e2m1_bits(code);
}

/// Mode 5 reads the same sixteen values out of THREADGROUP memory, which the
/// dispatch fills once from the arithmetic above before its row loop. A
/// threadgroup load is an SRAM access inside the core, so it is the arm that
/// separates "a lookup costs a load's issue slot" from "a lookup costs a trip
/// through the device cache hierarchy" -- which is all slice 71's device table
/// could have been measuring, since its 64 bytes fit in any cache.
template <uint MODE>
inline float inkling_expert_weight_in(uint code, threadgroup float* laneTable) {
    if (MODE == 5u || MODE == 9u) { return laneTable[code]; }
    return inkling_expert_weight<MODE>(code);
}

/// Mode 9 reads the same sixteen values out of a REGISTER held by the lane whose
/// index IS the value: lane `c` holds magnitude `c`, so `simd_shuffle(entry, c)`
/// is the lookup. That is the third address space for one table.
///
/// IT IS A MEASURED NEGATIVE, and the reason matters. The hypothesis was that a
/// threadgroup load is still a LOAD -- it queues on the memory unit beside the
/// weight rows and sixteen random nibbles across thirty-two lanes conflict in the
/// banks -- so a crossbar should be cheaper. On this part it is not: mode 9
/// measured **1.719 ms a visit against the threadgroup table's 0.983, i.e. 0.572x
/// (1.75x slower)**, and 0.699x of the arithmetic decode it was meant to replace
/// (slice 73, two runs, both exact). A `simd_shuffle` with a RUNTIME index is the
/// most expensive of the four address spaces, not the cheapest, so the form stays
/// built and unshipped as that arm.
///
/// It is a SIMD-GROUP COLLECTIVE, which is why mode 9's block loop is padded to a
/// uniform trip count and its vector branch is gated on a full block: a lane that
/// skipped either one would leave the group short, and the only symptom would be
/// another lane's value.
template <uint MODE>
inline float inkling_expert_table(
    uint code, threadgroup float* laneTable, float regEntry
) {
    if (MODE == 9u) { return simd_shuffle(regEntry, (ushort)code); }
    return laneTable[code];
}

/// The pair table's layout, shared with the host that fills it: 256 `float2`
/// entries -- entry `b` is the byte `b`'s two nibbles, low one first -- followed
/// by the sixteen single values. One buffer, so a dispatch binds one index.
#define INKLING_E2M1_PAIR_TABLE_FLOATS 512u
#define INKLING_E2M1_SINGLE_TABLE_FLOATS 16u

template <uint ROWS, bool ROUND, uint MODE = 0u>
inline void inkling_expert_row_group_body(
    device const uchar* weight,
    device const uchar* scales,
    device const float* input,
    device float* outVector,
    uint logicalColumns,
    uint weightRowStride,
    uint scaleRowStride,
    uint blockSize,
    bool layoutIsNVFP4,
    float outerScale,
    uint64_t weightOffset,
    uint64_t scaleOffset,
    // The plan form (slice 48). Nil is the constant form, which is what every
    // caller without a device-resolved route keeps using -- so a plan and a
    // constant dispatch run THIS body, and the slot base it uses becomes a
    // device value without a second copy of the arithmetic.
    device const InklingRouteEntry* plan,
    uint planIndex,
    uint64_t slotStride,
    bool planUsesGateUp,
    uint tid,
    uint group,
    uint rows,
    // The decode table, for the lookup modes: 256 `float2` pairs then the
    // sixteen single values, at `INKLING_E2M1_PAIR_TABLE_FLOATS` floats in.
    device const uchar* decodeTable,
    // Slice 72's threadgroup copy of the same sixteen values, for mode 5.
    threadgroup float* laneTable,
    // Slice 73's register copy, for mode 9: this lane's own magnitude, which the
    // block loop reads back through `simd_shuffle` when its nibble names it.
    float regEntry,
    // Whether this dispatch's activation base is 16-byte aligned. Two of the
    // branches below read the activation as `float4`, and a merely EVEN
    // intermediate width puts route `n`'s base at `n * intermediate`, which for
    // an odd multiple of two lands two floats in. Metal does not pad that: the
    // load reads rubbish for every route past the first. The caller knows the
    // route stride, so it passes the answer rather than this body guessing at a
    // pointer.
    bool activationAligned = true
) {
    if (plan != nullptr) {
        InklingRouteEntry entry = plan[planIndex];
        // The slot base lands in the same offsets a host-addressed slot puts in
        // the constants, before `vectorLoads` reads them -- a base that did not
        // move would take the packed path on an unaligned row.
        uint64_t base = (uint64_t)entry.slot * slotStride;
        weightOffset += base;
        scaleOffset += base;
        outerScale = planUsesGateUp ? entry.outerGateUp : entry.outerDown;
    }
    uint baseRow = group * ROWS;
    if (baseRow >= rows) { return; }
    uint groupRows = min(ROWS, rows - baseRow);
    uint blockCount = (logicalColumns + blockSize - 1) / blockSize;
    // Mode 9 reads a register through a group collective, so every lane of the
    // warp has to run the same number of iterations. The warp already runs
    // `ceil(blockCount / 32)` of them -- its slowest lane decides -- so padding
    // the bound to that count costs the warp NOTHING and makes the collective
    // legal: a padded lane re-reads the last block, and its scale is zeroed
    // below, which adds exactly +0.0 to the sum.
    uint blockLimit = MODE == 9u ? ((blockCount + 31u) / 32u) * 32u : blockCount;
    // A packed load needs every row it reads 8-byte aligned, and the group reads
    // ONE activation block for all of them, so it takes the vector path only
    // when the stride keeps every row of the group aligned as well.
    bool vectorLoads = ((weightOffset + (uint64_t)baseRow * weightRowStride) & 7u) == 0
        && (weightRowStride & 7u) == 0;
    uint64_t firstScale = scaleOffset + (uint64_t)baseRow * scaleRowStride;
    float sums[ROWS];
    #pragma unroll
    for (uint row = 0; row < ROWS; row++) { sums[row] = 0.0f; }

    for (uint block = tid; block < blockLimit; block += 32) {
        uint slot = MODE == 9u && block >= blockCount ? blockCount - 1u : block;
        uint first = slot * blockSize;
        device const float* in = input + first;
        // A ragged last block would split the warp across the two branches, and
        // mode 9's collective cannot run in a subset, so it takes the fallback
        // for the whole warp when the columns do not fill their blocks.
        bool vectors = layoutIsNVFP4 && vectorLoads && activationAligned
            && blockSize == 16
            && first + 16 <= logicalColumns
            && (MODE != 9u || (logicalColumns % blockSize) == 0u);
        if (vectors) {
            // Above the row loop on purpose: this is the traffic the group
            // exists to stop repeating.
            float4 act0 = *((device const float4*)(in));
            float4 act1 = *((device const float4*)(in + 4));
            float4 act2 = *((device const float4*)(in + 8));
            float4 act3 = *((device const float4*)(in + 12));
            #pragma unroll
            for (uint row = 0; row < ROWS; row++) {
                if (row >= groupRows) { break; }
                uint64_t weightBase = weightOffset
                    + (uint64_t)(baseRow + row) * weightRowStride;
                float scale = inkling_e4m3_bits(scales[firstScale + row * scaleRowStride + slot])
                    * outerScale;
                if (MODE == 9u && block >= blockCount) { scale = 0.0f; }
                ulong packed = *((device const ulong*)(weight + weightBase + (first >> 1)));
                if (MODE == 3u) {
                    // Two values per 8-byte table load: sixteen values cost
                    // eight loads and no integer arithmetic at all.
                    device const float2* pairs = (device const float2*)decodeTable;
                    float2 d0 = pairs[(uint)(packed & 0xFFu)];
                    float2 d1 = pairs[(uint)((packed >> 8) & 0xFFu)];
                    float2 d2 = pairs[(uint)((packed >> 16) & 0xFFu)];
                    float2 d3 = pairs[(uint)((packed >> 24) & 0xFFu)];
                    float2 d4 = pairs[(uint)((packed >> 32) & 0xFFu)];
                    float2 d5 = pairs[(uint)((packed >> 40) & 0xFFu)];
                    float2 d6 = pairs[(uint)((packed >> 48) & 0xFFu)];
                    float2 d7 = pairs[(uint)((packed >> 56) & 0xFFu)];
                    sums[row] += inkling_maybe_round(ROUND, d0.x * scale) * act0.x;
                    sums[row] += inkling_maybe_round(ROUND, d0.y * scale) * act0.y;
                    sums[row] += inkling_maybe_round(ROUND, d1.x * scale) * act0.z;
                    sums[row] += inkling_maybe_round(ROUND, d1.y * scale) * act0.w;
                    sums[row] += inkling_maybe_round(ROUND, d2.x * scale) * act1.x;
                    sums[row] += inkling_maybe_round(ROUND, d2.y * scale) * act1.y;
                    sums[row] += inkling_maybe_round(ROUND, d3.x * scale) * act1.z;
                    sums[row] += inkling_maybe_round(ROUND, d3.y * scale) * act1.w;
                    sums[row] += inkling_maybe_round(ROUND, d4.x * scale) * act2.x;
                    sums[row] += inkling_maybe_round(ROUND, d4.y * scale) * act2.y;
                    sums[row] += inkling_maybe_round(ROUND, d5.x * scale) * act2.z;
                    sums[row] += inkling_maybe_round(ROUND, d5.y * scale) * act2.w;
                    sums[row] += inkling_maybe_round(ROUND, d6.x * scale) * act3.x;
                    sums[row] += inkling_maybe_round(ROUND, d6.y * scale) * act3.y;
                    sums[row] += inkling_maybe_round(ROUND, d7.x * scale) * act3.z;
                    sums[row] += inkling_maybe_round(ROUND, d7.y * scale) * act3.w;
                } else if (MODE == 5u || MODE == 9u) {
                    // The threadgroup table (slice 72) and its register twin
                    // (slice 73): one lookup a value and no integer arithmetic,
                    // so the same sixteen values cost the issue slot a lookup
                    // needs and nothing else -- and the two arms differ only in
                    // which unit that lookup queues on.
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_expert_table<MODE>(packed & 0xFu, laneTable, regEntry) * scale) * act0.x;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_expert_table<MODE>((packed >> 4) & 0xFu, laneTable, regEntry) * scale) * act0.y;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_expert_table<MODE>((packed >> 8) & 0xFu, laneTable, regEntry) * scale) * act0.z;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_expert_table<MODE>((packed >> 12) & 0xFu, laneTable, regEntry) * scale) * act0.w;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_expert_table<MODE>((packed >> 16) & 0xFu, laneTable, regEntry) * scale) * act1.x;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_expert_table<MODE>((packed >> 20) & 0xFu, laneTable, regEntry) * scale) * act1.y;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_expert_table<MODE>((packed >> 24) & 0xFu, laneTable, regEntry) * scale) * act1.z;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_expert_table<MODE>((packed >> 28) & 0xFu, laneTable, regEntry) * scale) * act1.w;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_expert_table<MODE>((packed >> 32) & 0xFu, laneTable, regEntry) * scale) * act2.x;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_expert_table<MODE>((packed >> 36) & 0xFu, laneTable, regEntry) * scale) * act2.y;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_expert_table<MODE>((packed >> 40) & 0xFu, laneTable, regEntry) * scale) * act2.z;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_expert_table<MODE>((packed >> 44) & 0xFu, laneTable, regEntry) * scale) * act2.w;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_expert_table<MODE>((packed >> 48) & 0xFu, laneTable, regEntry) * scale) * act3.x;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_expert_table<MODE>((packed >> 52) & 0xFu, laneTable, regEntry) * scale) * act3.y;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_expert_table<MODE>((packed >> 56) & 0xFu, laneTable, regEntry) * scale) * act3.z;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_expert_table<MODE>((packed >> 60) & 0xFu, laneTable, regEntry) * scale) * act3.w;
                } else if (MODE == 4u) {
                    // The same table's sixteen single values: one 4-byte load a
                    // value, which is the arm that says whether the load COUNT
                    // is what the pair table is buying.
                    device const float* singles = (device const float*)(
                        decodeTable + INKLING_E2M1_PAIR_TABLE_FLOATS * sizeof(float)
                    );
                    sums[row] += inkling_maybe_round(ROUND,
                        singles[(uint)(packed & 0xFu)] * scale) * act0.x;
                    sums[row] += inkling_maybe_round(ROUND,
                        singles[(uint)((packed >> 4) & 0xFu)] * scale) * act0.y;
                    sums[row] += inkling_maybe_round(ROUND,
                        singles[(uint)((packed >> 8) & 0xFu)] * scale) * act0.z;
                    sums[row] += inkling_maybe_round(ROUND,
                        singles[(uint)((packed >> 12) & 0xFu)] * scale) * act0.w;
                    sums[row] += inkling_maybe_round(ROUND,
                        singles[(uint)((packed >> 16) & 0xFu)] * scale) * act1.x;
                    sums[row] += inkling_maybe_round(ROUND,
                        singles[(uint)((packed >> 20) & 0xFu)] * scale) * act1.y;
                    sums[row] += inkling_maybe_round(ROUND,
                        singles[(uint)((packed >> 24) & 0xFu)] * scale) * act1.z;
                    sums[row] += inkling_maybe_round(ROUND,
                        singles[(uint)((packed >> 28) & 0xFu)] * scale) * act1.w;
                    sums[row] += inkling_maybe_round(ROUND,
                        singles[(uint)((packed >> 32) & 0xFu)] * scale) * act2.x;
                    sums[row] += inkling_maybe_round(ROUND,
                        singles[(uint)((packed >> 36) & 0xFu)] * scale) * act2.y;
                    sums[row] += inkling_maybe_round(ROUND,
                        singles[(uint)((packed >> 40) & 0xFu)] * scale) * act2.z;
                    sums[row] += inkling_maybe_round(ROUND,
                        singles[(uint)((packed >> 44) & 0xFu)] * scale) * act2.w;
                    sums[row] += inkling_maybe_round(ROUND,
                        singles[(uint)((packed >> 48) & 0xFu)] * scale) * act3.x;
                    sums[row] += inkling_maybe_round(ROUND,
                        singles[(uint)((packed >> 52) & 0xFu)] * scale) * act3.y;
                    sums[row] += inkling_maybe_round(ROUND,
                        singles[(uint)((packed >> 56) & 0xFu)] * scale) * act3.z;
                    sums[row] += inkling_maybe_round(ROUND,
                        singles[(uint)((packed >> 60) & 0xFu)] * scale) * act3.w;
                } else {
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_expert_weight<MODE>((uint)(packed & 0xFu)) * scale) * act0.x;
                sums[row] += inkling_maybe_round(ROUND,
                    inkling_expert_weight<MODE>((uint)((packed >> 4) & 0xFu)) * scale) * act0.y;
                sums[row] += inkling_maybe_round(ROUND,
                    inkling_expert_weight<MODE>((uint)((packed >> 8) & 0xFu)) * scale) * act0.z;
                sums[row] += inkling_maybe_round(ROUND,
                    inkling_expert_weight<MODE>((uint)((packed >> 12) & 0xFu)) * scale) * act0.w;
                sums[row] += inkling_maybe_round(ROUND,
                    inkling_expert_weight<MODE>((uint)((packed >> 16) & 0xFu)) * scale) * act1.x;
                sums[row] += inkling_maybe_round(ROUND,
                    inkling_expert_weight<MODE>((uint)((packed >> 20) & 0xFu)) * scale) * act1.y;
                sums[row] += inkling_maybe_round(ROUND,
                    inkling_expert_weight<MODE>((uint)((packed >> 24) & 0xFu)) * scale) * act1.z;
                sums[row] += inkling_maybe_round(ROUND,
                    inkling_expert_weight<MODE>((uint)((packed >> 28) & 0xFu)) * scale) * act1.w;
                sums[row] += inkling_maybe_round(ROUND,
                    inkling_expert_weight<MODE>((uint)((packed >> 32) & 0xFu)) * scale) * act2.x;
                sums[row] += inkling_maybe_round(ROUND,
                    inkling_expert_weight<MODE>((uint)((packed >> 36) & 0xFu)) * scale) * act2.y;
                sums[row] += inkling_maybe_round(ROUND,
                    inkling_expert_weight<MODE>((uint)((packed >> 40) & 0xFu)) * scale) * act2.z;
                sums[row] += inkling_maybe_round(ROUND,
                    inkling_expert_weight<MODE>((uint)((packed >> 44) & 0xFu)) * scale) * act2.w;
                sums[row] += inkling_maybe_round(ROUND,
                    inkling_expert_weight<MODE>((uint)((packed >> 48) & 0xFu)) * scale) * act3.x;
                sums[row] += inkling_maybe_round(ROUND,
                    inkling_expert_weight<MODE>((uint)((packed >> 52) & 0xFu)) * scale) * act3.y;
                sums[row] += inkling_maybe_round(ROUND,
                    inkling_expert_weight<MODE>((uint)((packed >> 56) & 0xFu)) * scale) * act3.z;
                sums[row] += inkling_maybe_round(ROUND,
                    inkling_expert_weight<MODE>((uint)((packed >> 60) & 0xFu)) * scale) * act3.w;
                }
            }
        } else if (!layoutIsNVFP4 && vectorLoads && activationAligned && blockSize == 32
                   && first + 32 <= logicalColumns) {
            // The same alignment rule the NVFP4 branch above applies: the
            // activation base carries the route, and a route stride that is even
            // but not a multiple of four leaves these loads misaligned, which
            // Metal answers with rubbish rather than a fault.
            float4 act0 = *((device const float4*)(in));
            float4 act1 = *((device const float4*)(in + 4));
            float4 act2 = *((device const float4*)(in + 8));
            float4 act3 = *((device const float4*)(in + 12));
            float4 act4 = *((device const float4*)(in + 16));
            float4 act5 = *((device const float4*)(in + 20));
            float4 act6 = *((device const float4*)(in + 24));
            float4 act7 = *((device const float4*)(in + 28));
            #pragma unroll
            for (uint row = 0; row < ROWS; row++) {
                if (row >= groupRows) { break; }
                uint64_t weightBase = weightOffset
                    + (uint64_t)(baseRow + row) * weightRowStride;
                float scale = inkling_e8m0_bits(scales[firstScale + row * scaleRowStride + slot]);
                if (MODE == 9u && block >= blockCount) { scale = 0.0f; }
                device const uchar* w = weight + weightBase + first;
                #pragma unroll
                for (uint chunk = 0; chunk < 4; chunk++) {
                    ulong packed = *((device const ulong*)(w + 8 * chunk));
                    float4 lo = chunk == 0 ? act0 : (chunk == 1 ? act2 : (chunk == 2 ? act4 : act6));
                    float4 hi = chunk == 0 ? act1 : (chunk == 1 ? act3 : (chunk == 2 ? act5 : act7));
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_e4m3_bits((uint)(packed & 0xFFu)) * scale) * lo.x;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_e4m3_bits((uint)((packed >> 8) & 0xFFu)) * scale) * lo.y;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_e4m3_bits((uint)((packed >> 16) & 0xFFu)) * scale) * lo.z;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_e4m3_bits((uint)((packed >> 24) & 0xFFu)) * scale) * lo.w;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_e4m3_bits((uint)((packed >> 32) & 0xFFu)) * scale) * hi.x;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_e4m3_bits((uint)((packed >> 40) & 0xFFu)) * scale) * hi.y;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_e4m3_bits((uint)((packed >> 48) & 0xFFu)) * scale) * hi.z;
                    sums[row] += inkling_maybe_round(ROUND,
                        inkling_e4m3_bits((uint)((packed >> 56) & 0xFFu)) * scale) * hi.w;
                }
            }
        } else {
            // A partial last block, or a group a packed load cannot address. The
            // row loop goes OUTER here so each row's values still add in column
            // order, which is the block kernel's fallback exactly.
            uint extent = min(blockSize, logicalColumns - first);
            #pragma unroll
            for (uint row = 0; row < ROWS; row++) {
                if (row >= groupRows) { break; }
                uint64_t weightBase = weightOffset
                    + (uint64_t)(baseRow + row) * weightRowStride;
                uint scaleByte = scales[firstScale + row * scaleRowStride + slot];
                float scale = layoutIsNVFP4 ? inkling_e4m3_bits(scaleByte) * outerScale
                                            : inkling_e8m0_bits(scaleByte);
                // The same mask as the two vector branches: mode 9's padded lanes
                // must add exactly +0.0 on EVERY path, or the form is only exact
                // on the layout its probe happened to run.
                if (MODE == 9u && block >= blockCount) { scale = 0.0f; }
                if (layoutIsNVFP4) {
                    device const uchar* w = weight + weightBase + (first >> 1);
                    for (uint k = 0; k < extent; k++) {
                        uchar byte = w[k >> 1];
                        uint nibble = (k & 1u) == 0 ? (byte & 0xF) : (byte >> 4);
                        sums[row] += inkling_maybe_round(ROUND, inkling_expert_weight_in<MODE>(nibble, laneTable) * scale) * in[k];
                    }
                } else {
                    device const uchar* w = weight + weightBase + first;
                    for (uint k = 0; k < extent; k++) {
                        sums[row] += inkling_maybe_round(ROUND, inkling_e4m3_bits(w[k]) * scale) * in[k];
                    }
                }
            }
        }
    }
    #pragma unroll
    for (uint row = 0; row < ROWS; row++) {
        if (row >= groupRows) { break; }
        float total = simd_sum(sums[row]);
        if (tid == 0) { outVector[baseRow + row] = total; }
    }
}

#define INKLING_EXPERT_ROW_GROUP_KERNEL(NAME, ROWS, ROUND)                     \
kernel void NAME(                                                             \
    device const uchar* weight [[buffer(0)]],                                 \
    device const uchar* scales [[buffer(1)]],                                 \
    device const float* input [[buffer(2)]],                                  \
    device float* outVector [[buffer(3)]],                                    \
    constant uint32_t& logicalColumns [[buffer(4)]],                          \
    constant uint32_t& weightRowStride [[buffer(5)]],                         \
    constant uint32_t& scaleRowStride [[buffer(6)]],                          \
    constant uint32_t& blockSize [[buffer(7)]],                               \
    constant bool& layoutIsNVFP4 [[buffer(8)]],                               \
    constant float& outerScale [[buffer(9)]],                                 \
    constant uint64_t& weightOffset [[buffer(10)]],                           \
    constant uint64_t& scaleOffset [[buffer(11)]],                            \
    constant uint32_t& rows [[buffer(12)]],                                   \
    uint tid [[thread_position_in_threadgroup]],                              \
    uint group [[threadgroup_position_in_grid]]                               \
) {                                                                           \
    if (tid >= 32u) { return; }                                               \
    inkling_expert_row_group_body<ROWS, ROUND>(                               \
        weight, scales, input, outVector, logicalColumns, weightRowStride,    \
        scaleRowStride, blockSize, layoutIsNVFP4, outerScale, weightOffset,   \
        scaleOffset, nullptr, 0u, 0u, true, tid, group, rows, nullptr,        \
        nullptr, 0.0f);                                                       \
}

// The same body with a device-resolved route. It binds four arguments the
// constant form does not (13-16), so it is a kernel of its own rather than an
// optional binding: a caller either has a plan or it does not, and the mmap path
// keeps the argument list it was measured with.
#define INKLING_EXPERT_ROW_GROUP_PLAN_KERNEL(NAME, ROWS, ROUND)                \
kernel void NAME(                                                             \
    device const uchar* weight [[buffer(0)]],                                 \
    device const uchar* scales [[buffer(1)]],                                 \
    device const float* input [[buffer(2)]],                                  \
    device float* outVector [[buffer(3)]],                                    \
    constant uint32_t& logicalColumns [[buffer(4)]],                          \
    constant uint32_t& weightRowStride [[buffer(5)]],                         \
    constant uint32_t& scaleRowStride [[buffer(6)]],                          \
    constant uint32_t& blockSize [[buffer(7)]],                               \
    constant bool& layoutIsNVFP4 [[buffer(8)]],                               \
    constant float& outerScale [[buffer(9)]],                                 \
    constant uint64_t& weightOffset [[buffer(10)]],                           \
    constant uint64_t& scaleOffset [[buffer(11)]],                            \
    constant uint32_t& rows [[buffer(12)]],                                   \
    device const InklingRouteEntry* plan [[buffer(13)]],                      \
    constant uint32_t& planIndex [[buffer(14)]],                              \
    constant uint64_t& slotStride [[buffer(15)]],                             \
    constant bool& planUsesGateUp [[buffer(16)]],                             \
    uint tid [[thread_position_in_threadgroup]],                              \
    uint group [[threadgroup_position_in_grid]]                               \
) {                                                                           \
    if (tid >= 32u) { return; }                                               \
    inkling_expert_row_group_body<ROWS, ROUND>(                               \
        weight, scales, input, outVector, logicalColumns, weightRowStride,    \
        scaleRowStride, blockSize, layoutIsNVFP4, outerScale, weightOffset,   \
        scaleOffset, plan, planIndex, slotStride, planUsesGateUp, tid, group, \
        rows, nullptr, nullptr, 0.0f);                                        \
}

INKLING_EXPERT_ROW_GROUP_KERNEL(inkling_expert_row_group2_f32, 2, true)
INKLING_EXPERT_ROW_GROUP_KERNEL(inkling_expert_row_group4_f32, 4, true)
INKLING_EXPERT_ROW_GROUP_KERNEL(inkling_expert_row_group8_f32, 8, true)
// Two more instantiations of the same body, and as of slice 66 they have
// SWAPPED ROLES: `noround` is the production constant form (the mmap path's
// kernel) and `group1` is the CONTROL that keeps the per-value BF16 round.
//
// Slice 37 priced `noround` as the arm that says what `inkling_round_bf16`
// costs now that the loads are cheap; slice 65 then attributed the mixture leg
// and found that round to be 73-84% of the gap to a DeepSeek-layout twin of the
// same logical expert, at 35% of the leg in two processes. The round was never
// the reference's arithmetic: Transformers dequantizes the packed pair in the
// load dtype, which is FP32, so only a few hundred of a sampled 4,096 values
// are on the BF16 grid (`Tools/inkling2_reference_profile.py` records that
// measurement). Holding the dequantized weight at FP32 is therefore both the
// cheaper and the more faithful rule, and slice 66 made it the ONLY one the
// graph dispatches. `group1` stays in the library so the pre-slice-66 walk can
// be run as the other arm of the answer gate.
INKLING_EXPERT_ROW_GROUP_KERNEL(inkling_expert_row_group1_f32, 1, true)
INKLING_EXPERT_ROW_GROUP_KERNEL(inkling_expert_row_noround_f32, 1, false)
#undef INKLING_EXPERT_ROW_GROUP_KERNEL

// The width-1 body with the block SCALE hoisted out of its sixteen values, and,
// in the `_p32` form, read once for TWO blocks.
//
// Neither is a candidate: a per-16 scale multiplied into each VALUE and a scale
// multiplied into the block's accumulated dot are different numbers, and the
// `_p32` arm is worse than that -- it gives four blocks two scales. They exist
// as the arms that separate the per-value steps slice 37 priced TOGETHER:
// `inkling_expert_row_noround_f32` drops the round and takes the leg from 1.005
// to 0.728 ms, and nothing has priced the per-value scale multiply on its own,
// which is the step the DeepSeek port applies once per thirty-two values
// instead of once per value.
//
// Every load, the lane map and the reduction are
// `inkling_expert_row_group1_f32`'s, and the route handling is the plan-routes
// kernel's, so an arm differs from the shipped one in the value loop only. The
// one departure there is that a block's dot accumulates into its own float and
// meets the scale once -- which is what a per-block accumulator buys, and what
// the round makes impossible to keep exactly.
template <bool SCALE_PER_32>
inline void inkling_expert_row_hoist_body(
    device const uchar* weight,
    device const uchar* scales,
    device const float* input,
    device float* outVector,
    uint logicalColumns,
    uint weightRowStride,
    uint scaleRowStride,
    uint blockSize,
    float outerScale,
    uint64_t weightOffset,
    uint64_t scaleOffset,
    device const InklingRouteEntry* plan,
    uint planIndex,
    uint64_t slotStride,
    bool planUsesGateUp,
    uint tid,
    uint row,
    // Whether the activation base is 16-byte aligned; see
    // `inkling_expert_row_group_body`.
    bool activationAligned = true
) {
    if (plan != nullptr) {
        InklingRouteEntry entry = plan[planIndex];
        uint64_t base = (uint64_t)entry.slot * slotStride;
        weightOffset += base;
        scaleOffset += base;
        outerScale = planUsesGateUp ? entry.outerGateUp : entry.outerDown;
    }
    uint64_t weightBase = weightOffset + (uint64_t)row * weightRowStride;
    uint64_t scaleBase = scaleOffset + (uint64_t)row * scaleRowStride;
    uint blockCount = (logicalColumns + blockSize - 1) / blockSize;
    bool vectorLoads = (weightBase & 7u) == 0;
    float sum = 0.0f;
    for (uint block = tid; block < blockCount; block += 32) {
        uint first = block * blockSize;
        device const float* in = input + first;
        float scale = inkling_e4m3_bits(
            scales[scaleBase + (SCALE_PER_32 ? (block >> 1) : block)]) * outerScale;
        float acc = 0.0f;
        if (vectorLoads && activationAligned && blockSize == 16
            && first + 16 <= logicalColumns) {
            float4 act0 = *((device const float4*)(in));
            float4 act1 = *((device const float4*)(in + 4));
            float4 act2 = *((device const float4*)(in + 8));
            float4 act3 = *((device const float4*)(in + 12));
            ulong packed = *((device const ulong*)(weight + weightBase + (first >> 1)));
            acc += inkling_e2m1_bits((uint)(packed & 0xFu)) * act0.x;
            acc += inkling_e2m1_bits((uint)((packed >> 4) & 0xFu)) * act0.y;
            acc += inkling_e2m1_bits((uint)((packed >> 8) & 0xFu)) * act0.z;
            acc += inkling_e2m1_bits((uint)((packed >> 12) & 0xFu)) * act0.w;
            acc += inkling_e2m1_bits((uint)((packed >> 16) & 0xFu)) * act1.x;
            acc += inkling_e2m1_bits((uint)((packed >> 20) & 0xFu)) * act1.y;
            acc += inkling_e2m1_bits((uint)((packed >> 24) & 0xFu)) * act1.z;
            acc += inkling_e2m1_bits((uint)((packed >> 28) & 0xFu)) * act1.w;
            acc += inkling_e2m1_bits((uint)((packed >> 32) & 0xFu)) * act2.x;
            acc += inkling_e2m1_bits((uint)((packed >> 36) & 0xFu)) * act2.y;
            acc += inkling_e2m1_bits((uint)((packed >> 40) & 0xFu)) * act2.z;
            acc += inkling_e2m1_bits((uint)((packed >> 44) & 0xFu)) * act2.w;
            acc += inkling_e2m1_bits((uint)((packed >> 48) & 0xFu)) * act3.x;
            acc += inkling_e2m1_bits((uint)((packed >> 52) & 0xFu)) * act3.y;
            acc += inkling_e2m1_bits((uint)((packed >> 56) & 0xFu)) * act3.z;
            acc += inkling_e2m1_bits((uint)((packed >> 60) & 0xFu)) * act3.w;
        } else {
            uint extent = min(blockSize, logicalColumns - first);
            device const uchar* w = weight + weightBase + (first >> 1);
            for (uint k = 0; k < extent; k++) {
                uchar byte = w[k >> 1];
                uint nibble = (k & 1u) == 0 ? (byte & 0xF) : (byte >> 4);
                acc += inkling_e2m1_bits(nibble) * in[k];
            }
        }
        sum += acc * scale;
    }
    float total = simd_sum(sum);
    if (tid == 0) { outVector[row] = total; }
}

// The plan-routes argument list, so `Inkling2SlotProjection.encodePlannedRoutes`
// drives these unchanged and an arm differs from the shipped kernel in its value
// loop and nowhere else. Buffer 8 is deliberately absent (this body is the
// NVFP4 path only) and so is 12 (`rows`: the grid's x axis is the last row).
#define INKLING_EXPERT_HOIST_ROUTES_KERNEL(NAME, PER32)                        \
kernel void NAME(                                                             \
    device const uchar* weight [[buffer(0)]],                                 \
    device const uchar* scales [[buffer(1)]],                                 \
    device const float* input [[buffer(2)]],                                  \
    device float* outVector [[buffer(3)]],                                    \
    constant uint32_t& logicalColumns [[buffer(4)]],                          \
    constant uint32_t& weightRowStride [[buffer(5)]],                         \
    constant uint32_t& scaleRowStride [[buffer(6)]],                          \
    constant uint32_t& blockSize [[buffer(7)]],                               \
    constant float& outerScale [[buffer(9)]],                                 \
    constant uint64_t& weightOffset [[buffer(10)]],                           \
    constant uint64_t& scaleOffset [[buffer(11)]],                            \
    device const InklingRouteEntry* plan [[buffer(13)]],                      \
    constant uint64_t& slotStride [[buffer(15)]],                             \
    constant bool& planUsesGateUp [[buffer(16)]],                             \
    constant uint32_t& outputRouteStride [[buffer(17)]],                      \
    constant uint32_t& inputRouteStride [[buffer(18)]],                       \
    uint2 tid [[thread_position_in_threadgroup]],                             \
    uint2 group [[threadgroup_position_in_grid]]                              \
) {                                                                           \
    if (tid.x >= 32u) { return; }                                             \
    inkling_expert_row_hoist_body<PER32>(                                     \
        weight, scales,                                                       \
        input + (uint64_t)group.y * inputRouteStride,                         \
        outVector + (uint64_t)group.y * outputRouteStride,                    \
        logicalColumns, weightRowStride, scaleRowStride, blockSize,           \
        outerScale, weightOffset, scaleOffset,                                \
        plan, group.y, slotStride, planUsesGateUp, tid.x, group.x,           \
            (((uint64_t)group.y * inputRouteStride) & 3u) == 0);             \
}
INKLING_EXPERT_HOIST_ROUTES_KERNEL(inkling_expert_row_hoist_routes_f32, false)
INKLING_EXPERT_HOIST_ROUTES_KERNEL(inkling_expert_row_hoist_routes_p32_f32, true)
#undef INKLING_EXPERT_HOIST_ROUTES_KERNEL
// The width-1 body again, addressed by a route plan (slice 48). `group1_plan`
// is the ROUNDED control -- the shape the per-route mixture dispatched before
// slice 66 -- and `noround` is the production form, so the two plan kernels
// differ in the value loop only and a gate can walk either.
INKLING_EXPERT_ROW_GROUP_PLAN_KERNEL(inkling_expert_row_group1_plan_f32, 1, true)
INKLING_EXPERT_ROW_GROUP_PLAN_KERNEL(inkling_expert_row_group1_plan_noround_f32, 1, false)
#undef INKLING_EXPERT_ROW_GROUP_PLAN_KERNEL

// SLICE 56: the same width-1 body with the ROUTE on the grid's y axis.
//
// A visit's mixture used to dispatch four kernels per route -- thirty-two
// launches, 74% of the visit's whole dispatch census (`#55`). This instantiation
// issues each route's rows as the y coordinate of ONE grid, so every
// threadgroup does exactly what the per-route dispatch did: same plan entry,
// same input vector, same column order, same `simd_sum`. Nothing in a thread's
// arithmetic moves, which is why the fused form can be checked against the
// per-route form to the bit -- only which dispatch issued it changes.
//
// `outputRouteStride` is the destination's per-route slice width (`2 *
// intermediate` for gate/up, `hidden` for down), so buffer 3 keeps a route-0
// base and one buffer holds every route. `inputRouteStride` is the same for a
// per-route INPUT: the down projection's is `intermediate`, while gate/up's is
// ZERO because every route reads the same attention input. Buffer 14 is
// deliberately NOT declared: the route index comes from the grid, and a route
// kernel that bound it as well could disagree with its own grid.
#define INKLING_EXPERT_ROW_GROUP_PLAN_ROUTES_KERNEL(NAME, ROWS, ROUND)           \
kernel void NAME(                                                             \
    device const uchar* weight [[buffer(0)]],                                 \
    device const uchar* scales [[buffer(1)]],                                 \
    device const float* input [[buffer(2)]],                                  \
    device float* outVector [[buffer(3)]],                                    \
    constant uint32_t& logicalColumns [[buffer(4)]],                          \
    constant uint32_t& weightRowStride [[buffer(5)]],                         \
    constant uint32_t& scaleRowStride [[buffer(6)]],                          \
    constant uint32_t& blockSize [[buffer(7)]],                               \
    constant bool& layoutIsNVFP4 [[buffer(8)]],                               \
    constant float& outerScale [[buffer(9)]],                                 \
    constant uint64_t& weightOffset [[buffer(10)]],                           \
    constant uint64_t& scaleOffset [[buffer(11)]],                            \
    constant uint32_t& rows [[buffer(12)]],                                   \
    device const InklingRouteEntry* plan [[buffer(13)]],                      \
    constant uint64_t& slotStride [[buffer(15)]],                             \
    constant bool& planUsesGateUp [[buffer(16)]],                             \
    constant uint32_t& outputRouteStride [[buffer(17)]],                      \
    constant uint32_t& inputRouteStride [[buffer(18)]],                       \
    uint2 tid [[thread_position_in_threadgroup]],                             \
    uint2 group [[threadgroup_position_in_grid]]                              \
) {                                                                           \
    if (tid.x >= 32u) { return; }                                             \
    inkling_expert_row_group_body<ROWS, ROUND>(                               \
        weight, scales,                                                   \
        input + (uint64_t)group.y * inputRouteStride,                         \
        outVector + (uint64_t)group.y * outputRouteStride,                    \
        logicalColumns, weightRowStride, scaleRowStride, blockSize,           \
        layoutIsNVFP4, outerScale, weightOffset, scaleOffset,                 \
        plan, group.y, slotStride, planUsesGateUp, tid.x, group.x, rows,      \
        nullptr, nullptr, 0.0f,                                              \
            (((uint64_t)group.y * inputRouteStride) & 3u) == 0);             \
}
INKLING_EXPERT_ROW_GROUP_PLAN_ROUTES_KERNEL(inkling_expert_row_group1_plan_routes_f32, 1, true)
// The same fused route body with `inkling_round_bf16` dropped. Slice 65 priced
// the round with it (the arm that separates the round from the loads and the
// route axis, which the constant form cannot because its dispatch is thirty-two
// launches a visit), and slice 66 shipped the round-free body -- but NOT this
// spelling of it: `Inkling2ExpertRowDispatch.plannedRoutesKernelName` names the
// lane-table form (`inkling_expert_row_lanetable_plan_routes_f32`), which is
// this body plus a threadgroup-resident decode table. This kernel is the
// measured control it is compared against. The rounded twin
// above stays as the gate's other arm.
INKLING_EXPERT_ROW_GROUP_PLAN_ROUTES_KERNEL(
    inkling_expert_row_noround_plan_routes_f32, 1, false
)
#undef INKLING_EXPERT_ROW_GROUP_PLAN_ROUTES_KERNEL

// Slice 70's price arms (decode removed, weight load removed) and slice 71's two
// lookups (the pair table and the single-value table), all the SAME fused route
// body. Only a probe dispatches these until one of the lookups is measured; the
// macro above is what production instantiates.
#define INKLING_EXPERT_ROW_ABLATION_KERNEL(NAME, ABLATE)                        \
kernel void NAME(                                                             \
    device const uchar* weight [[buffer(0)]],                                 \
    device const uchar* scales [[buffer(1)]],                                 \
    device const float* input [[buffer(2)]],                                  \
    device float* outVector [[buffer(3)]],                                    \
    constant uint32_t& logicalColumns [[buffer(4)]],                          \
    constant uint32_t& weightRowStride [[buffer(5)]],                         \
    constant uint32_t& scaleRowStride [[buffer(6)]],                          \
    constant uint32_t& blockSize [[buffer(7)]],                               \
    constant bool& layoutIsNVFP4 [[buffer(8)]],                               \
    constant float& outerScale [[buffer(9)]],                                 \
    constant uint64_t& weightOffset [[buffer(10)]],                           \
    constant uint64_t& scaleOffset [[buffer(11)]],                            \
    constant uint32_t& rows [[buffer(12)]],                                   \
    device const InklingRouteEntry* plan [[buffer(13)]],                      \
    constant uint64_t& slotStride [[buffer(15)]],                             \
    constant bool& planUsesGateUp [[buffer(16)]],                             \
    constant uint32_t& outputRouteStride [[buffer(17)]],                      \
    constant uint32_t& inputRouteStride [[buffer(18)]],                       \
    device const uchar* decodeTable [[buffer(19)]],                           \
    uint2 tid [[thread_position_in_threadgroup]],                             \
    uint2 group [[threadgroup_position_in_grid]]                              \
) {                                                                           \
    if (tid.x >= 32u) { return; }                                             \
    inkling_expert_row_group_body<1, false, ABLATE>(                          \
        weight, scales,                                                       \
        input + (uint64_t)group.y * inputRouteStride,                         \
        outVector + (uint64_t)group.y * outputRouteStride,                    \
        logicalColumns, weightRowStride, scaleRowStride, blockSize,           \
        layoutIsNVFP4, outerScale, weightOffset, scaleOffset,                 \
        plan, group.y, slotStride, planUsesGateUp, tid.x, group.x, rows,      \
        decodeTable, nullptr, 0.0f,                                          \
            (((uint64_t)group.y * inputRouteStride) & 3u) == 0);             \
}
INKLING_EXPERT_ROW_ABLATION_KERNEL(inkling_expert_row_nodecode_plan_routes_f32, 1)
INKLING_EXPERT_ROW_ABLATION_KERNEL(inkling_expert_row_noload_plan_routes_f32, 2)
INKLING_EXPERT_ROW_ABLATION_KERNEL(inkling_expert_row_pairtable_plan_routes_f32, 3)
INKLING_EXPERT_ROW_ABLATION_KERNEL(inkling_expert_row_singletable_plan_routes_f32, 4)
INKLING_EXPERT_ROW_ABLATION_KERNEL(inkling_expert_row_folded_plan_routes_f32, 6)
#undef INKLING_EXPERT_ROW_ABLATION_KERNEL

// Slice 72's threadgroup-table form (mode 5): the same body, with the sixteen
// magnitudes staged into threadgroup memory once per dispatch. The fill is one
// `inkling_e2m1_bits` a lane before the row loop, i.e. amortised to nothing over
// a 1,152-column row, and the TABLE is what the inner loop reads.
#define INKLING_EXPERT_ROW_LANE_TABLE_KERNEL(NAME)                              \
kernel void NAME(                                                             \
    device const uchar* weight [[buffer(0)]],                                 \
    device const uchar* scales [[buffer(1)]],                                 \
    device const float* input [[buffer(2)]],                                  \
    device float* outVector [[buffer(3)]],                                    \
    constant uint32_t& logicalColumns [[buffer(4)]],                          \
    constant uint32_t& weightRowStride [[buffer(5)]],                         \
    constant uint32_t& scaleRowStride [[buffer(6)]],                          \
    constant uint32_t& blockSize [[buffer(7)]],                               \
    constant bool& layoutIsNVFP4 [[buffer(8)]],                               \
    constant float& outerScale [[buffer(9)]],                                 \
    constant uint64_t& weightOffset [[buffer(10)]],                           \
    constant uint64_t& scaleOffset [[buffer(11)]],                            \
    constant uint32_t& rows [[buffer(12)]],                                   \
    device const InklingRouteEntry* plan [[buffer(13)]],                      \
    constant uint64_t& slotStride [[buffer(15)]],                             \
    constant bool& planUsesGateUp [[buffer(16)]],                             \
    constant uint32_t& outputRouteStride [[buffer(17)]],                      \
    constant uint32_t& inputRouteStride [[buffer(18)]],                       \
    device const uchar* decodeTable [[buffer(19)]],                           \
    uint2 tid [[thread_position_in_threadgroup]],                             \
    uint2 group [[threadgroup_position_in_grid]]                              \
) {                                                                           \
    threadgroup float laneTable[INKLING_E2M1_SINGLE_TABLE_FLOATS];            \
    if (tid.x < INKLING_E2M1_SINGLE_TABLE_FLOATS) {                           \
        laneTable[tid.x] = inkling_e2m1_bits(tid.x);                          \
    }                                                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                          \
    if (tid.x >= 32u) { return; }                                             \
    inkling_expert_row_group_body<1, false, 5u>(                              \
        weight, scales,                                                       \
        input + (uint64_t)group.y * inputRouteStride,                         \
        outVector + (uint64_t)group.y * outputRouteStride,                     \
        logicalColumns, weightRowStride, scaleRowStride, blockSize,            \
        layoutIsNVFP4, outerScale, weightOffset, scaleOffset,                  \
        plan, group.y, slotStride, planUsesGateUp, tid.x, group.x, rows,       \
        decodeTable, laneTable, 0.0f,                                        \
            (((uint64_t)group.y * inputRouteStride) & 3u) == 0);             \
}
INKLING_EXPERT_ROW_LANE_TABLE_KERNEL(inkling_expert_row_lanetable_plan_routes_f32)
#undef INKLING_EXPERT_ROW_LANE_TABLE_KERNEL

// Slice 73's register-table form (mode 9): the same sixteen values, held one per
// lane, read back with a `simd_shuffle`. The threadgroup fill is KEPT because the
// FALLBACK path reads it -- a ragged or non-NVFP4 row must not shuffle -- so this
// instantiation differs from the lane table's in the value loop's address space
// and in nothing else.
#define INKLING_EXPERT_ROW_REG_TABLE_KERNEL(NAME)                               \
kernel void NAME(                                                             \
    device const uchar* weight [[buffer(0)]],                                 \
    device const uchar* scales [[buffer(1)]],                                 \
    device const float* input [[buffer(2)]],                                  \
    device float* outVector [[buffer(3)]],                                    \
    constant uint32_t& logicalColumns [[buffer(4)]],                          \
    constant uint32_t& weightRowStride [[buffer(5)]],                         \
    constant uint32_t& scaleRowStride [[buffer(6)]],                          \
    constant uint32_t& blockSize [[buffer(7)]],                               \
    constant bool& layoutIsNVFP4 [[buffer(8)]],                               \
    constant float& outerScale [[buffer(9)]],                                 \
    constant uint64_t& weightOffset [[buffer(10)]],                           \
    constant uint64_t& scaleOffset [[buffer(11)]],                            \
    constant uint32_t& rows [[buffer(12)]],                                   \
    device const InklingRouteEntry* plan [[buffer(13)]],                      \
    constant uint64_t& slotStride [[buffer(15)]],                             \
    constant bool& planUsesGateUp [[buffer(16)]],                             \
    constant uint32_t& outputRouteStride [[buffer(17)]],                      \
    constant uint32_t& inputRouteStride [[buffer(18)]],                       \
    device const uchar* decodeTable [[buffer(19)]],                           \
    uint2 tid [[thread_position_in_threadgroup]],                             \
    uint2 group [[threadgroup_position_in_grid]]                              \
) {                                                                           \
    threadgroup float laneTable[INKLING_E2M1_SINGLE_TABLE_FLOATS];            \
    if (tid.x < INKLING_E2M1_SINGLE_TABLE_FLOATS) {                           \
        laneTable[tid.x] = inkling_e2m1_bits(tid.x);                          \
    }                                                                         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                          \
    if (tid.x >= 32u) { return; }                                             \
    float regEntry = inkling_e2m1_bits(tid.x & 15u);                          \
    inkling_expert_row_group_body<1, false, 9u>(                              \
        weight, scales,                                                       \
        input + (uint64_t)group.y * inputRouteStride,                         \
        outVector + (uint64_t)group.y * outputRouteStride,                    \
        logicalColumns, weightRowStride, scaleRowStride, blockSize,           \
        layoutIsNVFP4, outerScale, weightOffset, scaleOffset,                 \
        plan, group.y, slotStride, planUsesGateUp, tid.x, group.x, rows,      \
        decodeTable, laneTable, regEntry,                                    \
            (((uint64_t)group.y * inputRouteStride) & 3u) == 0);             \
}
INKLING_EXPERT_ROW_REG_TABLE_KERNEL(inkling_expert_row_regtable_plan_routes_f32)
#undef INKLING_EXPERT_ROW_REG_TABLE_KERNEL

// Inkling 2's router selection: sigmoid every expert score, add the bias ONLY
// to steer which experts are chosen, then renormalize the SELECTED raw scores
// and scale. The bias never weights the output -- a softmax over the steered
// values would, and that is the mistake this kernel exists to avoid.
//
// One threadgroup per position; a lane holds one expert. `topK <= 8` for the
// published checkpoint, and a wider top-k keeps the same insertion sort.
kernel void inkling_router_topk_f32(
    device const float* scores [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device uint32_t* outIndices [[buffer(2)]],
    device float* outWeights [[buffer(3)]],
    constant uint32_t& numExperts [[buffer(4)]],
    constant uint32_t& topK [[buffer(5)]],
    constant float& routeScale [[buffer(6)]],
    // The bias's byte offset inside its shard, as a constant: a tensor offset
    // is not 256-byte aligned, so it cannot be the bind offset. F32 data, so
    // the offset is a multiple of four and the pointer cast is aligned.
    constant uint64_t& biasOffset [[buffer(7)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint position [[threadgroup_position_in_grid]]
) {
    device const float* rowScores = scores + ((uint64_t)position * numExperts);
    device const float* rowBias = bias + (biasOffset / 4);
    device uint32_t* indices = outIndices + ((uint64_t)position * topK);
    device float* weights = outWeights + ((uint64_t)position * topK);

    // Steered rank per expert, staged for the selection. A STRIDE, not
    // `tid < numExperts`: the threadgroup is 64 wide and the checkpoint has 128
    // experts, so a guard would leave half the ranks uninitialized.
    //
    // Every region starts on a 32-float boundary, because the rank loop writes
    // in STRIDES of the whole threadgroup: it touches `roundUp(numExperts, 64)`
    // slots, not `numExperts`, so packing the next region tight after it would
    // let a small expert count overwrite the chosen ids (a fixture with eight
    // experts did exactly that).
    uint rankStride = ((numExperts + 63) / 64) * 64;
    threadgroup float* rank = shared + 32;
    // The selection's own scratch, past the ranks: one chosen id per slot, and
    // one (rank, id) pair per warp for the cross-warp merge.
    threadgroup uint32_t* chosen = (threadgroup uint32_t*)(shared + 32 + rankStride);
    threadgroup float* warpRanks = shared + 32 + rankStride + 32;
    threadgroup uint32_t* warpIds =
        (threadgroup uint32_t*)(shared + 32 + rankStride + 32 + 16);
    for (uint e = tid; e < numExperts; e += tgSize) {
        float steered = rowScores[e] + rowBias[e];
        // A non-finite rank makes `simd_max` undefined and `rank[e] > bestRank`
        // false on every lane, so a round could leave the sentinel as its winner
        // and the caller would read an out-of-range bank. Folded to -infinity --
        // which no real score can be -- the way the mixture's top-k folds it.
        rank[e] = isfinite(steered) ? steered : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The selection is the threadgroup's, not one thread's: a lane owns every
    // 32nd expert and each of the k rounds is one `simd_max` over the steered
    // ranks. A tie goes to the LOWER expert id, which is the host sort's rule,
    // so the id is resolved with `simd_min` among the lanes at the max.
    //
    // Measured at the published shape (128 experts, top-k 8, 512 positions):
    // 1.135 -> 0.226 ms, 5.01x, with the indices identical to the single-thread
    // form on every slot of a fixture built to produce exact ties.
    uint lane = tid % 32;
    uint warp = tid / 32;
    uint warps = (tgSize + 31) / 32;
    uint k = min(topK, numExperts);
    for (uint i = 0; i < k; i++) {
        float bestRank = -INFINITY;
        uint bestIndex = 0xFFFFFFFFu;
        for (uint e = lane; e < numExperts; e += 32) {
            bool taken = false;
            for (uint j = 0; j < i; j++) { taken = taken || chosen[j] == e; }
            if (taken) { continue; }
            if (rank[e] > bestRank) { bestRank = rank[e]; bestIndex = e; }
        }
        float warpRank = simd_max(bestRank);
        uint warpIndex = simd_min(bestRank == warpRank ? bestIndex : 0xFFFFFFFFu);
        if (lane == 0) {
            warpRanks[warp] = warpRank;
            warpIds[warp] = warpIndex;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float best = -INFINITY;
            uint bestId = 0xFFFFFFFFu;
            for (uint w = 0; w < warps; w++) {
                float r = warpRanks[w];
                uint id = warpIds[w];
                if (r > best || (r == best && id < bestId)) { best = r; bestId = id; }
            }
            // Every remaining expert in this round was unusable (all -infinity
            // or NaN), so `simd_min` could only return the sentinel. It must
            // never reach the caller AS an expert id: expert 0 is in range and
            // deterministic, and `rowScores[indices[i]]` reads it below, so the
            // sentinel would be an out-of-bounds read (and `inkling_route_plan`
            // an out-of-range table lookup). This is the clamp the mixture's
            // top-k kernel applies for the same reason.
            chosen[i] = bestId == 0xFFFFFFFFu ? 0u : bestId;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        for (uint i = 0; i < k; i++) { indices[i] = chosen[i]; }
        // Weights: the SELECTED raw scores, renormalized and scaled.
        float total = 0.0f;
        for (uint i = 0; i < k; i++) { total += rowScores[indices[i]]; }
        for (uint i = 0; i < k; i++) {
            weights[i] = total > 0.0f ? rowScores[indices[i]] / total * routeScale : 0.0f;
        }
        // Ascending id order, which is what the host returns (`selected.sorted
        // { $0.index < $1.index }`) and what a caller pairing an index with its
        // weight relies on.
        for (uint i = 0; i + 1 < k; i++) {
            for (uint j = 0; j + 1 < k - i; j++) {
                if (indices[j] > indices[j + 1]) {
                    uint t = indices[j]; indices[j] = indices[j + 1]; indices[j + 1] = t;
                    float w = weights[j]; weights[j] = weights[j + 1]; weights[j + 1] = w;
                }
            }
        }
    }
}

// A per-head L2 clip with a learned scale, Inkling 2's q/k normalization:
// `x *= scale[head * headDim + d]`, then `x *= min(threshold / (||x|| + 1e-6), 1)`
// per head, then (full layers only) `x *= tau` where
// `tau = 1 + alpha * log(max((position + 1) / floor, 1))`.
// One threadgroup per head; the lanes split the head dimension.
kernel void inkling_l2_clip_scale_f32(
    device float* vector [[buffer(0)]],
    device const uchar* scaleBytes [[buffer(1)]],
    constant uint64_t& scaleOffset [[buffer(2)]],
    constant uint32_t& headDim [[buffer(3)]],
    constant float& threshold [[buffer(4)]],
    constant float& tau [[buffer(5)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint head [[threadgroup_position_in_grid]]
) {
    device float* row = vector + ((uint64_t)head * headDim);
    // The scale is BF16 in the shard and its byte offset is NOT buffer-aligned
    // (160 mod 256 here), so it is read through the offset rather than bound at
    // it: `setBuffer(offset:)` requires a 256-byte multiple and faults otherwise.
    device const uchar* headScaleBytes = scaleBytes + scaleOffset + ((uint64_t)head * headDim * 2);
    for (uint d = tid; d < headDim; d += tgSize) { row[d] *= read_bf16_unaligned(headScaleBytes + (uint64_t)d * 2); }
    float localSum = 0.0f;
    for (uint d = tid; d < headDim; d += tgSize) { localSum += row[d] * row[d]; }
    float norm = sqrt(threadgroup_reduce_sum(localSum, shared, tid, tgSize));
    float factor = min(threshold / (norm + 1e-6f), 1.0f) * tau;
    for (uint d = tid; d < headDim; d += tgSize) { row[d] *= factor; }
}

// `output[i] *= sigmoid(gate[i])`, the attention's output gate.
kernel void inkling_gate_multiply_f32(
    device float* output [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    constant uint32_t& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) { return; }
    output[gid] *= 1.0f / (1.0f + exp(-gate[gid]));
}

// One row of floats from one buffer to another at arbitrary bind offsets.
//
// A chunk prefill's convolution histories are pushed by a DISPATCH rather than
// a blit (slice 69): the push of position `i` has to land between position
// `i - 1`'s and position `i + 1`'s convolutions, and a blit cannot be encoded
// inside the compute encoder those run in. The offsets ride the bindings, so a
// slot row and a ring row are the same copy with different numbers.
kernel void inkling_copy_row_f32(
    device const float* source [[buffer(0)]],
    device float* destination [[buffer(1)]],
    constant uint32_t& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) { return; }
    destination[gid] = source[gid];
}

// A per-head L2 clip with NO learned scale, which is Inkling 2's key path: the
// reference multiplies only the queries by `q_l2_clip.scale` and clips the keys
// plainly. Its own kernel rather than a flag, because the scale-free form binds
// no scale buffer at all -- a sentinel offset still has to name one.
kernel void inkling_l2_clip_f32(
    device float* vector [[buffer(0)]],
    constant uint32_t& headDim [[buffer(1)]],
    constant float& threshold [[buffer(2)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint head [[threadgroup_position_in_grid]]
) {
    device float* row = vector + ((uint64_t)head * headDim);
    float localSum = 0.0f;
    for (uint d = tid; d < headDim; d += tgSize) { localSum += row[d] * row[d]; }
    float norm = sqrt(threadgroup_reduce_sum(localSum, shared, tid, tgSize));
    float factor = min(threshold / (norm + 1e-6f), 1.0f);
    for (uint d = tid; d < headDim; d += tgSize) { row[d] *= factor; }
}

// The router's activation, in place: the selection reads steered ranks but the
// weights are the SELECTED RAW scores' shares, so the scores must stay the
// sigmoid outputs the host holds, not the steered values.
kernel void inkling_sigmoid_inplace_f32(
    device float* scores [[buffer(0)]],
    constant uint32_t& count [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) { return; }
    scores[gid] = 1.0f / (1.0f + exp(-scores[gid]));
}

// `accumulator += weight * source`, elementwise. The mixture's per-expert
// contribution is scaled by its routing weight as it is folded in, so the
// weighted copy never has to exist on its own.
kernel void inkling_weighted_accumulate_f32(
    device float* accumulator [[buffer(0)]],
    device const float* source [[buffer(1)]],
    constant float& weight [[buffer(2)]],
    constant uint32_t& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) { return; }
    accumulator[gid] += weight * source[gid];
}

// The same fold with its weight read from the route plan (slice 48), so a
// mixture whose routing the host never saw can still fold in route order. The
// arithmetic is the kernel above, line for line; only where the scalar came
// from moved.
kernel void inkling_weighted_accumulate_plan_f32(
    device float* accumulator [[buffer(0)]],
    device const float* source [[buffer(1)]],
    constant uint32_t& count [[buffer(3)]],
    device const InklingRouteEntry* plan [[buffer(4)]],
    constant uint32_t& planIndex [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) { return; }
    accumulator[gid] += plan[planIndex].weight * source[gid];
}

// The same fold over EVERY route in ONE dispatch, in route order.
//
// The per-route form added each contribution to the accumulator buffer in turn,
// so route r's product landed on the sum the first r routes had built. This
// kernel keeps that exact order -- `sum` starts at the accumulated value and
// adds route 0, then 1, and so on -- and only stops writing the partial sum
// back to memory between them. `sourceRouteStride` is the source's per-route
// slice width, so the eight down projections live in one buffer.
kernel void inkling_weighted_accumulate_plan_routes_f32(
    device float* accumulator [[buffer(0)]],
    device const float* source [[buffer(1)]],
    constant uint32_t& count [[buffer(3)]],
    device const InklingRouteEntry* plan [[buffer(4)]],
    constant uint32_t& routeCount [[buffer(5)]],
    constant uint32_t& sourceRouteStride [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) { return; }
    float sum = accumulator[gid];
    for (uint route = 0; route < routeCount; route++) {
        sum = sum + plan[route].weight * source[(uint64_t)route * sourceRouteStride + gid];
    }
    accumulator[gid] = sum;
}

// The fused `w13` bank interleaves gate and up along its output dimension (even
// rows gate, odd rows up), so a SwiGLU over it reads PAIRS rather than two
// halves. Same arithmetic as `inkling_softcapped_swiglu_f32`, different layout:
// keeping them one kernel with a stride flag would put a branch in the inner
// loop of the hottest small kernel.
kernel void inkling_softcapped_swiglu_interleaved_f32(
    device const float* gateUp [[buffer(0)]],
    device float* outVector [[buffer(1)]],
    constant uint32_t& intermediate [[buffer(2)]],
    constant float& gateSoftcap [[buffer(3)]],
    constant float& upSoftcap [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= intermediate) { return; }
    float gate = gateUp[2 * gid];
    float up = gateUp[2 * gid + 1];
    float gated = tanh(gate / gateSoftcap) * gateSoftcap;
    float activated = gated * (1.0f / (1.0f + exp(-gate)));
    outVector[gid] = activated * (tanh(up / upSoftcap) * upSoftcap);
}

// The same SwiGLU with the ROUTE on the grid's y axis (slice 56): one dispatch
// over (route, column). Every expression is the per-route kernel's, in the same
// order, so an element's bits cannot move; the only change is that route 1's
// column 700 now rides the dispatch route 0's column 0 is in.
kernel void inkling_softcapped_swiglu_interleaved_routes_f32(
    device const float* gateUp [[buffer(0)]],
    device float* outVector [[buffer(1)]],
    constant uint32_t& intermediate [[buffer(2)]],
    constant float& gateSoftcap [[buffer(3)]],
    constant float& upSoftcap [[buffer(4)]],
    constant uint32_t& inputRouteStride [[buffer(5)]],
    constant uint32_t& outputRouteStride [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= intermediate) { return; }
    device const float* in = gateUp + (uint64_t)gid.y * inputRouteStride + 2 * gid.x;
    float gate = in[0];
    float up = in[1];
    float gated = tanh(gate / gateSoftcap) * gateSoftcap;
    float activated = gated * (1.0f / (1.0f + exp(-gate)));
    outVector[(uint64_t)gid.y * outputRouteStride + gid.x] =
        activated * (tanh(up / upSoftcap) * upSoftcap);
}

// The DYNAMIC short convolution of a full-attention K/V stream, one thread per
// channel: the static taps plus per-head taps projected from the projection's
// input, over the same history the static form reads, normalized by
// `sqrt(2 * kernel + 1)` instead of `sqrt(kernel + 1)`.
//
// `dynamic` is `[kvHeads][kernel]` and channel `c` belongs to head
// `c / headDim`, so every channel of one head shares a tap vector.
kernel void inkling_dynamic_conv_f32(
    device const float* current [[buffer(0)]],
    device const float* history [[buffer(1)]],
    device const float* staticTaps [[buffer(2)]],
    device const float* dynamicTaps [[buffer(3)]],
    device float* outVector [[buffer(4)]],
    constant uint32_t& channels [[buffer(5)]],
    constant uint32_t& tapCount [[buffer(6)]],
    constant uint32_t& historyRows [[buffer(7)]],
    constant uint32_t& headDim [[buffer(8)]],
    // The ring, as in `inkling_short_conv_f32`: oldest retained row at
    // `historyBase`, `historyDepth` slots, zero depth meaning linear.
    constant uint32_t& historyBase [[buffer(9)]],
    constant uint32_t& historyDepth [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= channels) { return; }
    uint head = gid / headDim;
    float x = current[gid];
    float convolved = 0.0f;
    // BOTH tap sets are LAG-indexed, unlike `conv1d.weight`'s oldest-first
    // order: `static_weight` is [kernel][channels] with index 0 the current
    // token, and `weight_proj`'s rows are [head][lag]. Reading the static taps
    // channel-major (the static kernel's layout) transposed them, and pairing
    // tap 0 with the oldest lag reversed them -- on full layers only, which is
    // why every local layer matched the host and the first full one did not.
    for (uint lag = 0; lag < tapCount; lag++) {
        float source = 0.0f;
        if (lag == 0) {
            source = x;
        } else if (lag - 1 < historyRows) {
            uint row = historyRows - lag;
            uint slot = historyDepth == 0 ? row : (historyBase + row) % historyDepth;
            source = history[slot * channels + gid];
        }
        convolved += (staticTaps[lag * channels + gid] + dynamicTaps[head * tapCount + lag]) * source;
    }
    outVector[gid] = (convolved + x) / sqrt((float)(2 * tapCount + 1));
}

// =============================================================================
// The message gate, fused: the controller's rank-64 vector and then its apply.
//
// The host rule (`Inkling2CPUForward.messageGate`) joins two UNWEIGHTED RMS
// norms of `current` and `message` into one 2*width buffer, projects that
// through `controllers.<role>.down_weight` to `gateRank`, projects the rank
// vector through `forget_weight` and `gain_weight` to the full width, and then
// applies `(1 - tanh(forget)) * current + tanh(gain) * message`. In the visit
// that is four host stages per gate and three gates per message-carrying visit,
// measured at 35.04 us a gate at the published widths -- 2.7 ms of a position.
// These two kernels are the same arithmetic on the device, in two dispatches
// instead of six, reading the same BF16 matrices the dense GEMMs read.
// =============================================================================

// The gate's rank-64 vector, in ONE dispatch: both unweighted RMS norms, the
// joined pair, and the down projection. One threadgroup per gate logit, each
// recomputing the two inverse norms -- they are reductions over `width` and
// every threadgroup needs them, so the redundancy is two extra passes over two
// rows and it saves materializing a 2*width joined buffer and paying a second
// dispatch for its norm.
kernel void inkling_gate_vector_f32(
    device const float* current [[buffer(0)]],
    device const float* message [[buffer(1)]],
    device const uchar* down [[buffer(2)]],
    device float* outVector [[buffer(3)]],
    constant uint32_t& width [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    // The tensor's byte offset inside its shard: not 256-byte aligned, so it
    // travels as a constant rather than as the bind offset.
    constant uint64_t& downOffset [[buffer(6)]],
    // The projection's ROW count, which is what bounds this grid. `outVector` is
    // `rank` floats and `row` is a threadgroup index, so a grid wider than
    // `rank` wrote past the end of the output AND read a whole BF16 row past the
    // end of the matrix. The host dispatches exactly `rank` threadgroups, so
    // this states the kernel's own bound rather than repairing a live overrun --
    // and it stays FIRST, because a threadgroup may only leave the dispatch
    // before any barrier.
    constant uint32_t& rank [[buffer(7)]],
    threadgroup float* sharedWarpSums [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= rank) { return; }
    float currentSquares = 0.0f;
    float messageSquares = 0.0f;
    for (uint i = tid; i < width; i += tgSize) {
        float a = current[i];
        float b = message[i];
        currentSquares += a * a;
        messageSquares += b * b;
    }
    // Two reductions back to back: `threadgroup_reduce_sum` opens with a barrier
    // for exactly this, so the first call's result is read before the second
    // call writes over its partials.
    float currentTotal = threadgroup_reduce_sum(currentSquares, sharedWarpSums, tid, tgSize);
    float messageTotal = threadgroup_reduce_sum(messageSquares, sharedWarpSums, tid, tgSize);
    float inverseCurrent = rsqrt(currentTotal / (float)width + eps);
    float inverseMessage = rsqrt(messageTotal / (float)width + eps);
    // Row `row` of a [rank][2 * width] BF16 matrix: the joined vector's first
    // `width` entries are the normalized `current`, the rest the normalized
    // `message`.
    device const uchar* rowBytes = down + downOffset + (uint64_t)row * (uint64_t)width * 4u;
    float local = 0.0f;
    for (uint i = tid; i < width; i += tgSize) {
        local += read_bf16_unaligned(rowBytes + (uint64_t)i * 2) * current[i] * inverseCurrent;
        local += read_bf16_unaligned(rowBytes + ((uint64_t)width + i) * 2) * message[i] * inverseMessage;
    }
    float total = threadgroup_reduce_sum(local, sharedWarpSums, tid, tgSize);
    if (tid == 0) { outVector[row] = total; }
}

// The gate's apply, in ONE dispatch: both full-width projections and the rule
// itself, one thread per output element. `current` may be `outVector` (the host
// rule's in-place form): a thread reads only its own index from both inputs.
kernel void inkling_gate_apply_f32(
    device const float* current [[buffer(0)]],
    device const float* message [[buffer(1)]],
    device const float* gate [[buffer(2)]],
    device const uchar* forget [[buffer(3)]],
    device const uchar* gain [[buffer(4)]],
    device float* outVector [[buffer(5)]],
    constant uint32_t& width [[buffer(6)]],
    constant uint32_t& rank [[buffer(7)]],
    constant uint64_t& forgetOffset [[buffer(8)]],
    constant uint64_t& gainOffset [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= width) { return; }
    device const uchar* forgetRow = forget + forgetOffset + (uint64_t)gid * (uint64_t)rank * 2u;
    device const uchar* gainRow = gain + gainOffset + (uint64_t)gid * (uint64_t)rank * 2u;
    float forgetValue = 0.0f;
    float gainValue = 0.0f;
    for (uint r = 0; r < rank; r++) {
        float coefficient = gate[r];
        forgetValue += read_bf16_unaligned(forgetRow + (uint64_t)r * 2) * coefficient;
        gainValue += read_bf16_unaligned(gainRow + (uint64_t)r * 2) * coefficient;
    }
    float keep = 1.0f - tanh(forgetValue);
    outVector[gid] = keep * current[gid] + tanh(gainValue) * message[gid];
}

// The dense projections in weight-only FP8 (E4M3 values, one E8M0 scale per
// 32x32 block), decoded through a table instead of a `pow` per value.
//
// A visit reads five BF16 projections -- the query up, the key and value downs,
// the output up and the attention gate -- and at the published widths they are
// 52.0 MB of BF16, read at 439 GB/s, which is this machine's measured coalesced
// ceiling. So no kernel form is left on them and the only lever is BYTES; but
// the borrowed MXFP8 decode (`dsv41_fp8_block32_gemv_rows`, measured as an arm
// on these shapes) reads HALF the bytes and lands at 0.86-1.01x, because
// `unpack_e4m3` calls `pow(2, exp - 7)` once per VALUE: the kernel is
// instruction-bound at ~7.5 operations a value while the BF16 form is
// bandwidth-bound at ~2.25, so 196 GB/s against 439.
//
// Two changes make the decode pay, and neither touches the arithmetic:
//   * a 256-entry table in threadgroup memory, indexed by the raw code byte
//     (the sign is IN the entry), built once per threadgroup from the
//     format's own definition, so a value costs ONE lookup;
//   * the block scale is a bit shift rather than an `exp2`, for the same
//     reason (E8M0 IS an exponent byte).
// Per 32-value block a lane now issues eight `uchar4` weight loads, eight
// `float4` input loads, 32 lookups and 32 FMAs -- ~2.6 operations a value -- so
// 26.8 MB a visit is read at the bandwidth ceiling instead of the decode rate.
// 0x7F is the format's NaN and the quantizer saturates at 0x7E, so the table's
// entry for it is the arithmetic's value rather than a branch in the inner
// loop.
//
// The buffers, the offsets, the two accumulators and the reduction are
// `bf16_gemv_rows`'s own; what differs is the weight's element format and the
// scale grid (32 consecutive output rows share one scale row, so
// `scaleRowBase` is `(row / 32) * blockCount`).
/// E4M3 (`float8_e4m3fn`) nearest-even for a MAGNITUDE, i.e. the rule
/// `Inkling2Element.encodeE4M3` reaches by exhaustive search, by bit
/// arithmetic. The sign is the caller's, and a NaN magnitude is outside the
/// rule (the checkpoint publishes none, and a corrupt weight is caught by the
/// block's own max being non-finite).
inline uchar inkling_e4m3_encode_magnitude(float magnitude) {
    if (!(magnitude > 0.0f)) return 0u;
    if (magnitude >= 448.0f) return 0x7Eu;          // the format's largest finite value
    if (magnitude < 0.0009765625f) return 0u;       // below half a subnormal step (2^-10)
    uint bits = as_type<uint>(magnitude);
    int exponent = int((bits >> 23) & 0xFFu) - 127;
    if (exponent < -6) {
        // Subnormal range: the step is 2^-9, so the code is the rounded count.
        return uchar(min(int(rint(magnitude * 512.0f)), 8));
    }
    uint mantissa = bits & 0x7FFFFFu;
    uint rounded = mantissa + 0x7FFFFu + ((mantissa >> 20) & 1u);
    int code = (exponent + 7) << 3;
    if ((rounded & 0x800000u) != 0u) { code += 8; }         // carry into the exponent
    else { code += int((rounded >> 20) & 0x7u); }
    if (code >= 0x7F) return 0x7Eu;                          // saturate, never NaN
    return uchar(code);
}

/// Fills a threadgroup-memory E4M3 decode table and barriers.
///
/// The table is indexed by the RAW BYTE, so it has 256 entries and the sign is
/// in the entry: the first cut sized it 128 (`code < 128`) while the kernels
/// index it with `w.x`, an unsigned byte, so every NEGATIVE code read past the
/// table into the partials and the block's negative half vanished -- invisible
/// on a fixture whose codes were all below 0x80 (`slice 57`).
///
/// The exponent is a float exponent field and the mantissa a multiply, so no
/// entry costs a `pow`; 0x7F is the format's NaN and the quantizer saturates at
/// 0x7E, so its entry is the arithmetic's value rather than a branch.
inline void inkling_fp8_build_table(threadgroup float* table, uint lane, uint laneCount) {
    for (uint code = lane; code < 256u; code += laneCount) {
        uint magnitudeBits = code & 0x7Fu;
        uint exponent = (magnitudeBits >> 3) & 0x0Fu;
        float magnitude = exponent == 0u
            ? (float)(magnitudeBits & 7u) * 0.001953125f
            : (1.0f + (float)(magnitudeBits & 7u) * 0.125f)
                * as_type<float>((exponent + 120u) << 23);
        table[code] = (code & 0x80u) != 0u ? -magnitude : magnitude;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/// One 32-value block of one output row: 32 codes against 32 inputs.
inline float inkling_fp8_block_dot(
    device const uchar* weights,
    float4 x0, float4 x1, float4 x2, float4 x3,
    float4 x4, float4 x5, float4 x6, float4 x7,
    threadgroup float* table
) {
    uchar4 w0 = *(device const uchar4*)(weights);
    uchar4 w1 = *(device const uchar4*)(weights + 4u);
    uchar4 w2 = *(device const uchar4*)(weights + 8u);
    uchar4 w3 = *(device const uchar4*)(weights + 12u);
    uchar4 w4 = *(device const uchar4*)(weights + 16u);
    uchar4 w5 = *(device const uchar4*)(weights + 20u);
    uchar4 w6 = *(device const uchar4*)(weights + 24u);
    uchar4 w7 = *(device const uchar4*)(weights + 28u);
    float blockDot0 = 0.0f;
    blockDot0 += table[w0.x] * x0.x;
    blockDot0 += table[w0.y] * x0.y;
    blockDot0 += table[w0.z] * x0.z;
    blockDot0 += table[w0.w] * x0.w;
    blockDot0 += table[w1.x] * x1.x;
    blockDot0 += table[w1.y] * x1.y;
    blockDot0 += table[w1.z] * x1.z;
    blockDot0 += table[w1.w] * x1.w;
    blockDot0 += table[w2.x] * x2.x;
    blockDot0 += table[w2.y] * x2.y;
    blockDot0 += table[w2.z] * x2.z;
    blockDot0 += table[w2.w] * x2.w;
    blockDot0 += table[w3.x] * x3.x;
    blockDot0 += table[w3.y] * x3.y;
    blockDot0 += table[w3.z] * x3.z;
    blockDot0 += table[w3.w] * x3.w;
    float blockDot1 = 0.0f;
    blockDot1 += table[w4.x] * x4.x;
    blockDot1 += table[w4.y] * x4.y;
    blockDot1 += table[w4.z] * x4.z;
    blockDot1 += table[w4.w] * x4.w;
    blockDot1 += table[w5.x] * x5.x;
    blockDot1 += table[w5.y] * x5.y;
    blockDot1 += table[w5.z] * x5.z;
    blockDot1 += table[w5.w] * x5.w;
    blockDot1 += table[w6.x] * x6.x;
    blockDot1 += table[w6.y] * x6.y;
    blockDot1 += table[w6.z] * x6.z;
    blockDot1 += table[w6.w] * x6.w;
    blockDot1 += table[w7.x] * x7.x;
    blockDot1 += table[w7.y] * x7.y;
    blockDot1 += table[w7.z] * x7.z;
    blockDot1 += table[w7.w] * x7.w;
    return blockDot0 + blockDot1;
}

kernel void inkling_fp8_block32_gemv_rows(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const float* inputVector [[buffer(2)]],
    device float* outputVector [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    constant uint32_t& inputRowStride [[buffer(8)]],
    constant uint32_t& outputRowStride [[buffer(9)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (inDim == 0u || outDim == 0u || (inDim % 32u) != 0u) return;

    // The table first, then a barrier: it is the only threadgroup-memory the
    // decode reads, and every lane reads every entry it looks up.
    inkling_fp8_build_table(shared, lane, laneCount);
    threadgroup float* table = shared;
    threadgroup float* partials = shared + 256;

    uint32_t row = groupIdx % outDim;
    uint32_t tokenIdx = groupIdx / outDim;
    uint32_t inStride = inputRowStride != 0u ? inputRowStride : inDim;
    uint32_t outStride = outputRowStride != 0u ? outputRowStride : outDim;
    uint32_t blockCount = inDim / 32u;
    uint32_t scaleRowBase = (row / 32u) * blockCount;
    device const uchar* wRow = rawWeightBuffer + weightOffset + ((uint64_t)row * inDim);
    device const uchar* sRow = rawScaleBuffer + scaleOffset + scaleRowBase;
    device const float* xRow = inputVector + ((uint64_t)tokenIdx * inStride);

    // One accumulator per lane, because the block loop is STRIDED across the
    // lanes: a lane takes every `laneCount`-th block, so at the published widths
    // it runs twice, not 72 times. (A second accumulator used to sit here and
    // was never added to anything -- `dot1` stayed 0.0f.)
    float dot0 = 0.0f;
    for (uint32_t block = lane; block < blockCount; block += laneCount) {
        // E8M0 IS an exponent byte, so the scale is the float with that field.
        // Byte 0 (which the quantizer emits only for an all-zero block) decodes
        // to +0.0, which is the same contribution.
        float blockScale = as_type<float>(uint32_t(sRow[block]) << 23);
        uint32_t base = block * 32u;
        device const float* x = xRow + base;
        float4 x0 = *(device const float4*)(x);
        float4 x1 = *(device const float4*)(x + 4u);
        float4 x2 = *(device const float4*)(x + 8u);
        float4 x3 = *(device const float4*)(x + 12u);
        float4 x4 = *(device const float4*)(x + 16u);
        float4 x5 = *(device const float4*)(x + 20u);
        float4 x6 = *(device const float4*)(x + 24u);
        float4 x7 = *(device const float4*)(x + 28u);
        dot0 += inkling_fp8_block_dot(wRow + base, x0, x1, x2, x3, x4, x5, x6, x7, table)
            * blockScale;
    }

    float warpTotal = simd_sum(dot0);
    if (laneCount <= 32u) {
        if (lane == 0u) {
            outputVector[((uint64_t)tokenIdx * outStride) + row] = warpTotal;
        }
        return;
    }
    if (laneInSimd == 0u) partials[simdIdx] = warpTotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        float total = 0.0f;
        for (uint32_t group = 0; group < simdCount; ++group) {
            total += partials[group];
        }
        outputVector[((uint64_t)tokenIdx * outStride) + row] = total;
    }
}

/// MSL Kernel: the FP8 store's projection for a full block of eight positions.
///
/// `inkling_fp8_block32_gemv_rows` gives a threadgroup one (row, position)
/// pair, so a block of eight positions re-reads the same weight row eight times
/// AND builds its 256-entry decode table eight times. Here a threadgroup owns
/// one output row, decodes the row once, and keeps one accumulator per
/// position, so the weight bytes, the table and every table lookup in them are
/// paid once.
///
/// It is `bf16_gemv_rows8`'s trade at the FP8 decode: that kernel measured
/// 3.8-5.4x against eight of its own single-position dispatches on the three
/// published shapes the store carries, while the per-position kernel's own
/// `positions: 8` dispatch (`rows * 8` threadgroups) measured 0.68-1.61x -- it
/// re-reads the weight per position and is a wash. What the slot form costs is
/// the INPUT: a threadgroup reads every position's vector for the length of its
/// row, so the eight-position activations are re-read once per output row.
///
/// Grid: (outDim, 1, 1), one threadgroup per output row; position `p` is read
/// and written at `p * inStride` / `p * outStride`. The summation order is
/// therefore NOT the single-position kernel's (one accumulator per position
/// instead of two chains of sixteen), so its output is bounded against the host
/// rule rather than bit-exact.
kernel void inkling_fp8_block32_gemv_rows8(
    device const uchar* rawWeightBuffer [[buffer(0)]],
    device const uchar* rawScaleBuffer [[buffer(1)]],
    device const float* inputVector [[buffer(2)]],
    device float* outputVector [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    constant uint32_t& inputRowStride [[buffer(8)]],
    constant uint32_t& outputRowStride [[buffer(9)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (inDim == 0u || outDim == 0u || row >= outDim || (inDim % 32u) != 0u) return;

    inkling_fp8_build_table(shared, lane, laneCount);
    threadgroup float* table = shared;
    // Eight positions, one float each per 32 lanes, laid out warp-major at
    // `simdIdx * 8`: the tail is `8 * simdgroups` floats long, NOT the
    // single-position kernel's one float per warp (the host sizes it from the
    // lane count).
    threadgroup float* partials = shared + 256;

    uint32_t inStride = inputRowStride != 0u ? inputRowStride : inDim;
    uint32_t outStride = outputRowStride != 0u ? outputRowStride : outDim;
    uint32_t blockCount = inDim / 32u;
    uint32_t scaleRowBase = (row / 32u) * blockCount;
    device const uchar* wRow = rawWeightBuffer + weightOffset + ((uint64_t)row * inDim);
    device const uchar* sRow = rawScaleBuffer + scaleOffset + scaleRowBase;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float acc4 = 0.0f;
    float acc5 = 0.0f;
    float acc6 = 0.0f;
    float acc7 = 0.0f;
    for (uint32_t block = lane; block < blockCount; block += laneCount) {
        // E8M0 IS an exponent byte; byte 0 decodes to +0.0, which is the same
        // contribution (see the single-position kernel).
        float blockScale = as_type<float>(uint32_t(sRow[block]) << 23);
        uint32_t base = block * 32u;
        device const uchar* w = wRow + base;
        device const float* x0 = inputVector + base;
        device const float* x1 = x0 + inStride;
        device const float* x2 = x0 + 2u * inStride;
        device const float* x3 = x0 + 3u * inStride;
        device const float* x4 = x0 + 4u * inStride;
        device const float* x5 = x0 + 5u * inStride;
        device const float* x6 = x0 + 6u * inStride;
        device const float* x7 = x0 + 7u * inStride;
        for (uint32_t group = 0u; group < 8u; ++group) {
            uchar4 codes = *(device const uchar4*)(w + group * 4u);
            float w0 = table[codes.x] * blockScale;
            float w1 = table[codes.y] * blockScale;
            float w2 = table[codes.z] * blockScale;
            float w3 = table[codes.w] * blockScale;
            uint32_t at = group * 4u;
            float4 a0 = *(device const float4*)(x0 + at);
            float4 a1 = *(device const float4*)(x1 + at);
            float4 a2 = *(device const float4*)(x2 + at);
            float4 a3 = *(device const float4*)(x3 + at);
            float4 a4 = *(device const float4*)(x4 + at);
            float4 a5 = *(device const float4*)(x5 + at);
            float4 a6 = *(device const float4*)(x6 + at);
            float4 a7 = *(device const float4*)(x7 + at);
            acc0 += w0 * a0.x + w1 * a0.y + w2 * a0.z + w3 * a0.w;
            acc1 += w0 * a1.x + w1 * a1.y + w2 * a1.z + w3 * a1.w;
            acc2 += w0 * a2.x + w1 * a2.y + w2 * a2.z + w3 * a2.w;
            acc3 += w0 * a3.x + w1 * a3.y + w2 * a3.z + w3 * a3.w;
            acc4 += w0 * a4.x + w1 * a4.y + w2 * a4.z + w3 * a4.w;
            acc5 += w0 * a5.x + w1 * a5.y + w2 * a5.z + w3 * a5.w;
            acc6 += w0 * a6.x + w1 * a6.y + w2 * a6.z + w3 * a6.w;
            acc7 += w0 * a7.x + w1 * a7.y + w2 * a7.z + w3 * a7.w;
        }
    }

    float sum0 = simd_sum(acc0);
    float sum1 = simd_sum(acc1);
    float sum2 = simd_sum(acc2);
    float sum3 = simd_sum(acc3);
    float sum4 = simd_sum(acc4);
    float sum5 = simd_sum(acc5);
    float sum6 = simd_sum(acc6);
    float sum7 = simd_sum(acc7);
    if (laneCount <= 32u) {
        if (lane == 0u) {
            uint64_t blockOut = row;
            outputVector[blockOut + 0u * outStride] = sum0;
            outputVector[blockOut + 1u * outStride] = sum1;
            outputVector[blockOut + 2u * outStride] = sum2;
            outputVector[blockOut + 3u * outStride] = sum3;
            outputVector[blockOut + 4u * outStride] = sum4;
            outputVector[blockOut + 5u * outStride] = sum5;
            outputVector[blockOut + 6u * outStride] = sum6;
            outputVector[blockOut + 7u * outStride] = sum7;
        }
        return;
    }
    if (laneInSimd == 0u) {
        uint32_t base = simdIdx * 8u;
        partials[base + 0u] = sum0;
        partials[base + 1u] = sum1;
        partials[base + 2u] = sum2;
        partials[base + 3u] = sum3;
        partials[base + 4u] = sum4;
        partials[base + 5u] = sum5;
        partials[base + 6u] = sum6;
        partials[base + 7u] = sum7;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        float total0 = 0.0f;
        float total1 = 0.0f;
        float total2 = 0.0f;
        float total3 = 0.0f;
        float total4 = 0.0f;
        float total5 = 0.0f;
        float total6 = 0.0f;
        float total7 = 0.0f;
        for (uint32_t group = 0; group < simdCount; ++group) {
            uint32_t base = group * 8u;
            total0 += partials[base + 0u];
            total1 += partials[base + 1u];
            total2 += partials[base + 2u];
            total3 += partials[base + 3u];
            total4 += partials[base + 4u];
            total5 += partials[base + 5u];
            total6 += partials[base + 6u];
            total7 += partials[base + 7u];
        }
        uint64_t blockOut = row;
        outputVector[blockOut + 0u * outStride] = total0;
        outputVector[blockOut + 1u * outStride] = total1;
        outputVector[blockOut + 2u * outStride] = total2;
        outputVector[blockOut + 3u * outStride] = total3;
        outputVector[blockOut + 4u * outStride] = total4;
        outputVector[blockOut + 5u * outStride] = total5;
        outputVector[blockOut + 6u * outStride] = total6;
        outputVector[blockOut + 7u * outStride] = total7;
    }
}

// The weight-side half of `inkling_fp8_block32_gemv_rows`: one BF16 matrix
// quantized to E4M3 with one E8M0 scale per 32x32 block.
//
// The rule is `Inkling2ProjectionQuantization`'s, and this kernel has to produce
// its BYTES, not merely something close: the scale is the smallest power of two
// that keeps the block's largest magnitude inside E4M3's 448, and a code is the
// format's own nearest-even rounding of value / scale. A host loop doing the
// same for this model's 624M values would take minutes (the format's reference
// encoder searches all 128 codes per value), which is why the load quantizes on
// the device: one threadgroup per block, 128 lanes over the block's 1,024
// values, a threadgroup max, then the encode.
kernel void inkling_quantize_e4m3_block32(
    device const ushort* source [[buffer(0)]],
    device uchar* codes [[buffer(1)]],
    device uchar* scales [[buffer(2)]],
    constant uint64_t& sourceOffset [[buffer(3)]],
    constant uint64_t& codeOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& rows [[buffer(6)]],
    constant uint32_t& columns [[buffer(7)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]]
) {
    uint32_t columnBlocks = columns / 32u;
    uint32_t rowBlocks = rows / 32u;
    if (columnBlocks == 0u || rowBlocks == 0u || group >= columnBlocks * rowBlocks) return;
    uint32_t columnBlock = group % columnBlocks;
    uint32_t rowBlock = group / columnBlocks;
    device const ushort* src = source + (sourceOffset / 2u)
        + ((uint64_t)(rowBlock * 32u) * columns + columnBlock * 32u);
    device uchar* dst = codes + codeOffset
        + ((uint64_t)(rowBlock * 32u) * columns + columnBlock * 32u);

    float localMax = 0.0f;
    for (uint index = tid; index < 1024u; index += tgSize) {
        uint64_t at = (uint64_t)(index / 32u) * columns + (index % 32u);
        localMax = fmax(localMax, fabs(bf16_to_fp32(src[at])));
    }
    float blockMax = threadgroup_reduce_max(localMax, shared, tid, tgSize);

    // The scale, byte for byte the host rule's.
    uint scaleByte = 0u;
    if (blockMax > 0.0f && isfinite(blockMax)) {
        float wanted = blockMax / 448.0f;
        int exponent = ilogb(wanted);
        if (exp2((float)exponent) < wanted) { exponent += 1; }
        int biased = exponent + 127;
        if (biased > 0) { scaleByte = uint(min(biased, 0xFE)); }
    }
    if (tid == 0u) {
        uint64_t at = (uint64_t)(rowBlock * columnBlocks + columnBlock);
        scales[scaleOffset + at] = uchar(scaleByte);
    }
    // Byte 0 is the zero block: its values are zero, so a zero scale writes the
    // same zeros `decode_e8m0_scale` would.
    float scale = scaleByte == 0u ? 0.0f : exp2((float)(int(scaleByte) - 127));
    for (uint index = tid; index < 1024u; index += tgSize) {
        uint64_t at = (uint64_t)(index / 32u) * columns + (index % 32u);
        float value = bf16_to_fp32(src[at]);
        uchar code = 0u;
        if (scale > 0.0f) {
            if (isnan(value)) {
                code = 0x7Fu;
            } else {
                code = inkling_e4m3_encode_magnitude(fabs(value) / scale);
                if (value < 0.0f
                    || (value == 0.0f && (as_type<uint>(value) & 0x80000000u) != 0u)) {
                    code |= 0x80u;
                }
            }
        }
        dst[at] = code;
    }
}

// ============================================================================
// NemoChonk (Mistral 5 Nano) — the device graph's kernels.
//
// Every rounding point here is transcribed from `NemoChonkForward.swift`, not
// "cleaned up": the wide-residual read rounds its factor and its mix to BF16
// before the RMSNorm, the write rounds the result, the RMSNorm rounds its
// output, and the clamped-ReLU² rounds at the OUTPUT. Those are the difference
// between "matches the host" and "matches to 1e-2".
// ============================================================================

/// Round a float to BF16 (round-to-nearest-even) and back, bit for bit the
/// host's `NemoChonkElement.roundToBF16`.
inline float nemo_round_bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return as_type<float>(((bits >> 16) | 0x0040u) << 16);
    }
    uint rounding = 0x7FFFu + ((bits >> 16) & 1u);
    uint rounded = (bits + rounding) >> 16;
    return as_type<float>(rounded << 16);
}

/// Round a float to the nearest E4M3 value (round-to-nearest-even, saturating
/// at ±448), the host's `NemoChonkElement.roundToE4M3`.
inline float nemo_round_e4m3(float value) {
    uint bits = as_type<uint>(value);
    uint sign = bits & 0x80000000u;
    uint magnitude = bits & 0x7FFFFFFFu;
    if (magnitude > 0x7F800000u) return value;
    if (magnitude >= 0x43E00000u) return as_type<float>(sign | 0x43E00000u);
    if (magnitude < 0x3C800000u) {
        float m = rint(fabs(value) * 512.0f);
        if (m == 0.0f) return as_type<float>(sign);
        if (m >= 8.0f) return as_type<float>(sign | 0x3C800000u);
        float mag = m * 0.001953125f;
        return sign != 0u ? -mag : mag;
    }
    int e = (int)((magnitude >> 23) & 0xFFu) - 127;
    uint mantissa = magnitude & 0x7FFFFFu;
    uint top3 = mantissa >> 20;
    uint rest = mantissa & 0xFFFFFu;
    uint m = top3;
    if (rest > 0x80000u || (rest == 0x80000u && (top3 & 1u) == 1u)) m += 1u;
    if (m == 8u) { m = 0u; e += 1; }
    if (e > 8 || (e == 8 && m > 6u)) return as_type<float>(sign | 0x43E00000u);
    return as_type<float>(sign | ((uint)(e + 127) << 23) | (m << 20));
}

/// The reference's load-time MXFP8 conversion, one element:
/// `e4m3(clamp(w / scale)) * scale`, written back as BF16.
///
/// The dequantized value is BF16-exact (E4M3 has 3 mantissa bits and the scale
/// is a power of two), which is why the device can hold the converted weight in
/// the same 2 bytes the stored BF16 took.
kernel void nemo_mxfp8_dequantize(
    device const uchar* weight [[buffer(0)]],
    constant uint64_t& weightOffset [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    constant uint64_t& scaleOffset [[buffer(3)]],
    device ushort* output [[buffer(4)]],
    constant uint32_t& columns [[buffer(5)]],
    constant uint32_t& total [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= total) return;
    uint col = gid % columns;
    uint row = gid / columns;
    uint blocks = columns / 32u;
    // Byte-addressed, unaligned: safetensors offsets are not guaranteed to be
    // 4-byte aligned, and the host reads the same F32 values unaligned.
    float s = read_f32_unaligned(
        scale + scaleOffset + ((uint64_t)row * blocks + (col / 32u)) * 4u
    );
    float w = read_bf16_unaligned(weight + weightOffset + (uint64_t)gid * 2u);
    float q = s > 0.0f ? nemo_round_e4m3(w / s) * s : 0.0f;
    output[gid] = (ushort)(as_type<uint>(nemo_round_bf16(q)) >> 16);
}

/// Seed the three residual streams from one embedding row.
kernel void nemo_embedding_seed(
    device const ushort* embeddings [[buffer(0)]],
    constant uint64_t& weightOffset [[buffer(1)]],
    constant uint32_t& token [[buffer(2)]],
    constant uint32_t& dim [[buffer(3)]],
    constant uint32_t& numResiduals [[buffer(4)]],
    device float* streams [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= dim) return;
    float value = bf16_to_fp32(embeddings[(weightOffset / 2u) + (uint64_t)token * dim + gid]);
    for (uint s = 0; s < numResiduals; s++) {
        streams[(uint64_t)s * dim + gid] = value;
    }
}

/// The wide-residual READ: `mix = sum_s bf16(sigmoid(read_logit_s)) * x_s`,
/// round the mix to BF16, then RMSNorm with the BF16 gain, rounded to BF16.
///
/// ONE THREADGROUP PER POSITION of the block. The per-position form dispatched
/// this kernel once per slot with a single threadgroup -- 25,856 dispatches
/// over a 256-position prefill, the largest single consumer of the graph's
/// 196,025 launches, and each one left 39 of a 40-core GPU's cores idle.
/// `slots` threadgroups in one dispatch is the same arithmetic (each
/// threadgroup still owns its own reduction and its own `shared` array) and
/// measured 7.83x on the isolated shape.
///
/// The streams and the output are slot-major, so position `slot` is a byte
/// offset: `streams + slot * numResiduals * dim` and `output + slot * dim`.
/// A decode position is `slots = 1` and one threadgroup, exactly as before.
kernel void nemo_wide_residual_read(
    device const float* streams [[buffer(0)]],
    device const uchar* readLogit [[buffer(1)]],
    constant uint64_t& readLogitOffset [[buffer(2)]],
    device const uchar* normWeight [[buffer(3)]],
    constant uint64_t& normWeightOffset [[buffer(4)]],
    device float* output [[buffer(5)]],
    constant uint32_t& dim [[buffer(6)]],
    constant uint32_t& numResiduals [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    constant uint32_t& slots [[buffer(9)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint slot [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]]
) {
    if (slot >= slots) return;
    device const float* slotStreams = streams + (uint64_t)slot * numResiduals * dim;
    device float* slotOutput = output + (uint64_t)slot * dim;
    float factor[8];
    for (uint s = 0; s < numResiduals; s++) {
        float logit = read_bf16_unaligned(readLogit + readLogitOffset + (uint64_t)s * 2u);
        factor[s] = nemo_round_bf16(1.0f / (1.0f + exp(-logit)));
    }
    float sum = 0.0f;
    for (uint i = tid; i < dim; i += tgSize) {
        float mix = 0.0f;
        for (uint s = 0; s < numResiduals; s++) {
            mix += factor[s] * slotStreams[(uint64_t)s * dim + i];
        }
        mix = nemo_round_bf16(mix);
        slotOutput[i] = mix;
        sum += mix * mix;
    }
    float total = threadgroup_reduce_sum(sum, shared, tid, tgSize);
    // `1.0f / sqrt(...)`, not `rsqrt(...)`: the host's `rmsNorm` computes
    // `1 / sqrtf(sum / count + eps)`, and `rsqrt` is a different instruction
    // with a different last bit. The device/host parity gate holds this kernel
    // to the host's own numbers, so the two spellings have to be the same one.
    float inv = 1.0f / sqrt(total / (float)dim + eps);
    for (uint i = tid; i < dim; i += tgSize) {
        float gain = read_bf16_unaligned(normWeight + normWeightOffset + (uint64_t)i * 2u);
        slotOutput[i] = nemo_round_bf16(slotOutput[i] * inv * gain);
    }
}

/// The wide-residual WRITE: `x_s = bf16(update * 2*sigmoid(write_logit_s) +
/// x_s * (1 - max_forget * sigmoid(-retention_logit_s)))`, for a whole block
/// in ONE dispatch of `slots * numResiduals * dim` threads.
///
/// The per-position form was one dispatch of `numResiduals * dim` threads per
/// slot -- 18,432 launches over a 256-position prefill, the second largest
/// consumer of the graph's dispatches. `slot` is the high part of the flat
/// index and the slot-major buffers make it a byte offset, so the arithmetic
/// is unchanged. A decode position is `slots = 1`.
kernel void nemo_wide_residual_write(
    device float* streams [[buffer(0)]],
    device const float* update [[buffer(1)]],
    device const uchar* writeLogit [[buffer(2)]],
    constant uint64_t& writeLogitOffset [[buffer(3)]],
    device const uchar* retentionLogit [[buffer(4)]],
    constant uint64_t& retentionLogitOffset [[buffer(5)]],
    constant uint32_t& dim [[buffer(6)]],
    constant uint32_t& numResiduals [[buffer(7)]],
    constant float& maxForget [[buffer(8)]],
    constant uint32_t& slots [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    uint perSlot = numResiduals * dim;
    uint slot = gid / perSlot;
    if (slot >= slots) return;
    uint within = gid % perSlot;
    uint s = within / dim;
    uint i = within % dim;
    device float* slotStreams = streams + (uint64_t)slot * perSlot;
    device const float* slotUpdate = update + (uint64_t)slot * dim;
    float write = 2.0f * (1.0f / (1.0f + exp(-read_bf16_unaligned(writeLogit + writeLogitOffset + (uint64_t)s * 2u))));
    float retention = 1.0f - maxForget * (1.0f / (1.0f + exp(read_bf16_unaligned(retentionLogit + retentionLogitOffset + (uint64_t)s * 2u))));
    float x = slotUpdate[i] * write + slotStreams[(uint64_t)s * dim + i] * retention;
    slotStreams[(uint64_t)s * dim + i] = nemo_round_bf16(x);
}


/// One segment of the GDP width-4 causal convolution, then SiLU.
///
/// The host concatenates `[q|k|v]` and convolves each segment with its own
/// filter; `stateOffset` is the segment's channel offset in the block's conv
/// state and `outputOffset` its offset in the concatenated output.
kernel void nemo_gdp_conv_silu(
    device const float* input [[buffer(0)]],
    device const uchar* weight [[buffer(1)]],
    constant uint64_t& weightOffset [[buffer(2)]],
    device float* state [[buffer(3)]],
    constant uint32_t& stateOffset [[buffer(4)]],
    device float* output [[buffer(5)]],
    constant uint32_t& outputOffset [[buffer(6)]],
    constant uint32_t& channels [[buffer(7)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= channels) return;
    uint64_t wBase = weightOffset + (uint64_t)c * 8u;
    float w0 = read_bf16_unaligned(weight + wBase + 0u);
    float w1 = read_bf16_unaligned(weight + wBase + 2u);
    float w2 = read_bf16_unaligned(weight + wBase + 4u);
    float w3 = read_bf16_unaligned(weight + wBase + 6u);
    uint sBase = (stateOffset + c) * 3u;
    float acc = state[sBase + 0u] * w0 + state[sBase + 1u] * w1
        + state[sBase + 2u] * w2 + input[c] * w3;
    state[sBase + 0u] = state[sBase + 1u];
    state[sBase + 1u] = state[sBase + 2u];
    state[sBase + 2u] = input[c];
    // `acc * (1 / (1 + exp(-acc)))`, the host's `x * sigmoid(x)` spelling:
    // `acc / (1 + exp(-acc))` is a different rounding of the same value.
    output[outputOffset + c] = acc * (1.0f / (1.0f + exp(-acc)));
}

/// The GDP width-4 causal convolution over a whole BLOCK of positions, ONE
/// THREAD PER CHANNEL walking the block's slots in order.
///
/// The per-position form dispatched this once per slot -- 24,576 launches over
/// a 256-position prefill, the largest single consumer of the graph's
/// dispatches. The recurrence is per CHANNEL along the sequence: channel c's
/// state after position p is position p-1's output for that channel, and the
/// channels are independent. So one thread per channel can walk the block's
/// slots in slot order and do exactly the arithmetic the per-position kernel
/// did, in exactly the same order -- the state is a single buffer per block
/// and the input and output are slot-major, so the slot is a byte offset.
///
/// A decode position is `slots = 1` and one iteration.
kernel void nemo_gdp_conv_silu_slots(
    device const float* input [[buffer(0)]],
    device const uchar* weight [[buffer(1)]],
    constant uint64_t& weightOffset [[buffer(2)]],
    device float* state [[buffer(3)]],
    constant uint32_t& stateOffset [[buffer(4)]],
    device float* output [[buffer(5)]],
    constant uint32_t& outputOffset [[buffer(6)]],
    constant uint32_t& channels [[buffer(7)]],
    constant uint32_t& inputSlotStride [[buffer(8)]],
    constant uint32_t& outputSlotStride [[buffer(9)]],
    constant uint32_t& slots [[buffer(10)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= channels) return;
    uint64_t wBase = weightOffset + (uint64_t)c * 8u;
    float w0 = read_bf16_unaligned(weight + wBase + 0u);
    float w1 = read_bf16_unaligned(weight + wBase + 2u);
    float w2 = read_bf16_unaligned(weight + wBase + 4u);
    float w3 = read_bf16_unaligned(weight + wBase + 6u);
    uint sBase = (stateOffset + c) * 3u;
    float s0 = state[sBase + 0u];
    float s1 = state[sBase + 1u];
    float s2 = state[sBase + 2u];
    for (uint slot = 0; slot < slots; slot++) {
        float x = input[(uint64_t)slot * inputSlotStride + c];
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        s0 = s1;
        s1 = s2;
        s2 = x;
        output[(uint64_t)slot * outputSlotStride + outputOffset + c] =
            acc * (1.0f / (1.0f + exp(-acc)));
    }
    state[sBase + 0u] = s0;
    state[sBase + 1u] = s1;
    state[sBase + 2u] = s2;
}

/// `log1p(t)` for a non-negative `t`: the series below 1e-3 (where `log(1+t)`
/// loses the low bits), `log(1+t)` above. Metal has no `log1p`.
inline float nemo_log1p(float t) {
    if (t < 1e-3f) return t - 0.5f * t * t + (1.0f / 3.0f) * t * t * t;
    return log(1.0f + t);
}

/// The GDP gates: `alpha = exp(-exp(A_log) * softplus(decay + dt_bias))`,
/// `beta = sigmoid(beta_logits)`, for a whole block in ONE dispatch.
///
/// The per-position form was one dispatch of `max(vHeads, totalBeta)` = 72
/// threads per slot -- 8,192 launches over a 256-position prefill, each one
/// two warps on a 40-core GPU. `slots * max(vHeads, totalBeta)` threads with
/// the slot as the high part of the index is the same arithmetic: the decay,
/// beta-logit, alpha and beta buffers are slot-major, so the slot is a byte
/// offset. A decode position is `slots = 1`.
kernel void nemo_gdp_gates(
    device const float* decay [[buffer(0)]],
    device const float* betaLogits [[buffer(1)]],
    device const uchar* aLog [[buffer(2)]],
    constant uint64_t& aLogOffset [[buffer(3)]],
    device const uchar* dtBias [[buffer(4)]],
    constant uint64_t& dtBiasOffset [[buffer(5)]],
    device float* alpha [[buffer(6)]],
    device float* beta [[buffer(7)]],
    constant uint32_t& vHeads [[buffer(8)]],
    constant uint32_t& totalBeta [[buffer(9)]],
    constant uint32_t& slots [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    uint perSlot = max(vHeads, totalBeta);
    uint slot = gid / perSlot;
    if (slot >= slots) return;
    uint local = gid % perSlot;
    device const float* slotDecay = decay + (uint64_t)slot * vHeads;
    device const float* slotBetaLogits = betaLogits + (uint64_t)slot * totalBeta;
    device float* slotAlpha = alpha + (uint64_t)slot * vHeads;
    device float* slotBeta = beta + (uint64_t)slot * totalBeta;
    if (local < vHeads) {
        float x = slotDecay[local]
            + read_bf16_unaligned(dtBias + dtBiasOffset + (uint64_t)local * 2u);
        float a = read_bf16_unaligned(aLog + aLogOffset + (uint64_t)local * 2u);
        float sp = x <= 20.0f ? nemo_log1p(exp(x)) : x;
        slotAlpha[local] = exp(-exp(a) * sp);
    }
    if (local < totalBeta) {
        slotBeta[local] = 1.0f / (1.0f + exp(-slotBetaLogits[local]));
    }
}

/// L2-normalize `slots * vectorsPerSlot` vectors of `width` floats:
/// `v / sqrt(|v|^2 + eps)`, ONE THREADGROUP PER VECTOR in a single dispatch.
///
/// The per-position form dispatched this once per slot with `vectors` (24 or
/// 72) threadgroups -- 16,384 launches over a 256-position prefill. The input
/// and output are slot-major, so a vector's slot is `v / vectorsPerSlot` and
/// its base is a slot stride plus the slot's own offset within the buffer.
/// A decode position is `slots = 1` and the strides are unused.
kernel void nemo_l2_normalize(
    device const float* input [[buffer(0)]],
    constant uint32_t& inputOffset [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint32_t& width [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    constant uint32_t& vectorsPerSlot [[buffer(5)]],
    constant uint32_t& inputSlotStride [[buffer(6)]],
    constant uint32_t& outputSlotStride [[buffer(7)]],
    constant uint32_t& slots [[buffer(8)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint v [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]]
) {
    uint slot = v / vectorsPerSlot;
    if (slot >= slots) return;
    uint local = v % vectorsPerSlot;
    device const float* in = input + inputOffset + (uint64_t)slot * inputSlotStride
        + (uint64_t)local * width;
    device float* out = output + (uint64_t)slot * outputSlotStride
        + (uint64_t)local * width;
    float sum = 0.0f;
    for (uint i = tid; i < width; i += tgSize) sum += in[i] * in[i];
    float total = threadgroup_reduce_sum(sum, shared, tid, tgSize);
    float inv = 1.0f / sqrt(total + eps);
    for (uint i = tid; i < width; i += tgSize) out[i] = in[i] * inv;
}

/// The GDP Householder delta rule, one thread per (head, row) of the state.
/// The GDP Householder delta rule over a whole BLOCK of positions, ONE THREAD
/// PER (head, row) walking the block's slots in order.
///
/// The per-position form dispatched this once per slot -- 8,192 launches over
/// a 256-position prefill, and `testTheGDPHouseholdersShare` measured the
/// kernel at 588 ms of a 2.40 s wall (24.5%). The recurrence is per (head,
/// row): a row's state at position p is that row's state at position p-1, and
/// the rows are independent. So one thread per (head, row) can walk the
/// block's slots in slot order and do exactly the arithmetic the per-position
/// kernel did, in exactly the same order -- the same `c = 0..qkDim`
/// accumulation for `u`, the same order for the row update, the same order for
/// the final dot -- so the two are bit-identical.
///
/// The state is a single buffer per block (it is the recurrence), so it is not
/// slot-major; the six per-position inputs and the output are. A decode
/// position is `slots = 1` and one iteration.
kernel void nemo_gdp_householder_slots(
    device float* state [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device const float* kq [[buffer(3)]],
    device const float* conv [[buffer(4)]],
    constant uint32_t& vOffset [[buffer(5)]],
    device const float* qh [[buffer(6)]],
    device float* output [[buffer(7)]],
    constant uint32_t& vHeads [[buffer(8)]],
    constant uint32_t& vDim [[buffer(9)]],
    constant uint32_t& qkDim [[buffer(10)]],
    constant uint32_t& householder [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    constant uint32_t& alphaSlotStride [[buffer(13)]],
    constant uint32_t& betaSlotStride [[buffer(14)]],
    constant uint32_t& kqSlotStride [[buffer(15)]],
    constant uint32_t& convSlotStride [[buffer(16)]],
    constant uint32_t& qhSlotStride [[buffer(17)]],
    constant uint32_t& outputSlotStride [[buffer(18)]],
    constant uint32_t& slots [[buffer(19)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= vHeads * vDim) return;
    uint h = gid / vDim;
    uint r = gid % vDim;
    device float* row = state + ((uint64_t)h * vDim + r) * qkDim;
    for (uint slot = 0; slot < slots; slot++) {
        device const float* slotAlpha = alpha + (uint64_t)slot * alphaSlotStride;
        device const float* slotBeta = beta + (uint64_t)slot * betaSlotStride;
        device const float* slotKq = kq + (uint64_t)slot * kqSlotStride;
        device const float* slotConv = conv + (uint64_t)slot * convSlotStride;
        device const float* slotQh = qh + (uint64_t)slot * qhSlotStride;
        device float* slotOut = output + (uint64_t)slot * outputSlotStride;
        float a = slotAlpha[h];
        for (uint c = 0; c < qkDim; c++) row[c] *= a;
        for (uint j = 0; j < householder; j++) {
            device const float* kj = slotKq + (uint64_t)(h * householder + j) * qkDim;
            float u = 0.0f;
            for (uint c = 0; c < qkDim; c++) u += row[c] * kj[c];
            float delta = slotBeta[h * householder + j]
                * (slotConv[vOffset + (uint64_t)(h * householder + j) * vDim + r] - u);
            for (uint c = 0; c < qkDim; c++) row[c] += delta * kj[c];
        }
        device const float* q = slotQh + (uint64_t)h * qkDim;
        float dot = 0.0f;
        for (uint c = 0; c < qkDim; c++) dot += row[c] * q[c];
        slotOut[gid] = dot * scale;
    }
}

/// The GDP Householder delta rule over a block, with the row state read and
/// written as `float4` -- the same arithmetic in the same summation order as
/// `nemo_gdp_householder_slots` (bit-identical: 0 output and 0 state
/// differences over the published geometry), and 2.82x faster isolated
/// (0.131 ms against 0.370 ms for a block of eight at 32 threads per
/// threadgroup). The `float4` loads let the 128-wide row walk issue four
/// values per instruction instead of one.
kernel void nemo_gdp_householder_slots_vec4(
    device float* state [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device const float* kq [[buffer(3)]],
    device const float* conv [[buffer(4)]],
    constant uint32_t& vOffset [[buffer(5)]],
    device const float* qh [[buffer(6)]],
    device float* output [[buffer(7)]],
    constant uint32_t& vHeads [[buffer(8)]],
    constant uint32_t& vDim [[buffer(9)]],
    constant uint32_t& qkDim [[buffer(10)]],
    constant uint32_t& householder [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    constant uint32_t& alphaSlotStride [[buffer(13)]],
    constant uint32_t& betaSlotStride [[buffer(14)]],
    constant uint32_t& kqSlotStride [[buffer(15)]],
    constant uint32_t& convSlotStride [[buffer(16)]],
    constant uint32_t& qhSlotStride [[buffer(17)]],
    constant uint32_t& outputSlotStride [[buffer(18)]],
    constant uint32_t& slots [[buffer(19)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= vHeads * vDim) return;
    uint h = gid / vDim;
    uint r = gid % vDim;
    device float* row = state + ((uint64_t)h * vDim + r) * qkDim;
    uint q4 = qkDim / 4u;
    for (uint slot = 0; slot < slots; slot++) {
        device const float* slotAlpha = alpha + (uint64_t)slot * alphaSlotStride;
        device const float* slotBeta = beta + (uint64_t)slot * betaSlotStride;
        device const float* slotKq = kq + (uint64_t)slot * kqSlotStride;
        device const float* slotConv = conv + (uint64_t)slot * convSlotStride;
        device const float* slotQh = qh + (uint64_t)slot * qhSlotStride;
        device float* slotOut = output + (uint64_t)slot * outputSlotStride;
        float a = slotAlpha[h];
        device float4* row4 = (device float4*)row;
        for (uint c = 0; c < q4; c++) {
            float4 v = row4[c];
            row4[c] = v * a;
        }
        for (uint j = 0; j < householder; j++) {
            device const float4* kj4 = (device const float4*)(
                slotKq + (uint64_t)(h * householder + j) * qkDim);
            float u = 0.0f;
            for (uint c = 0; c < q4; c++) {
                float4 rv = row4[c];
                float4 kv = kj4[c];
                u += rv.x * kv.x;
                u += rv.y * kv.y;
                u += rv.z * kv.z;
                u += rv.w * kv.w;
            }
            float delta = slotBeta[h * householder + j]
                * (slotConv[vOffset + (uint64_t)(h * householder + j) * vDim + r] - u);
            for (uint c = 0; c < q4; c++) {
                float4 rv = row4[c];
                float4 kv = kj4[c];
                rv.x += delta * kv.x;
                rv.y += delta * kv.y;
                rv.z += delta * kv.z;
                rv.w += delta * kv.w;
                row4[c] = rv;
            }
        }
        device const float4* q4p = (device const float4*)(slotQh + (uint64_t)h * qkDim);
        float dot = 0.0f;
        for (uint c = 0; c < q4; c++) {
            float4 rv = row4[c];
            float4 qv = q4p[c];
            dot += rv.x * qv.x;
            dot += rv.y * qv.y;
            dot += rv.z * qv.z;
            dot += rv.w * qv.w;
        }
        slotOut[gid] = dot * scale;
    }
}

/// The GDP Householder delta rule over a block, with the 128-wide row state held
/// in registers across every slot: loaded once and stored once per dispatch.
///
/// The float4 kernel re-reads and re-writes the row from device memory for each
/// slot (eight times per block of eight); this one keeps the 32 `float4`s in
/// registers. Bit-identical to `nemo_gdp_householder_slots_vec4` (0 output and
/// 0 state bit differences) and 1.248x faster isolated (0.105 ms against 0.131
/// ms for a block of eight at 32 threads per threadgroup).
///
/// The dispatch is guarded on the host: `qkDim` must be 128 (the published
/// geometry), otherwise the kernel returns without writing and the host uses
/// the general `nemo_gdp_householder_slots_vec4`.
kernel void nemo_gdp_householder_slots_vec4_registers(
    device float* state [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device const float* kq [[buffer(3)]],
    device const float* conv [[buffer(4)]],
    constant uint32_t& vOffset [[buffer(5)]],
    device const float* qh [[buffer(6)]],
    device float* output [[buffer(7)]],
    constant uint32_t& vHeads [[buffer(8)]],
    constant uint32_t& vDim [[buffer(9)]],
    constant uint32_t& qkDim [[buffer(10)]],
    constant uint32_t& householder [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    constant uint32_t& alphaSlotStride [[buffer(13)]],
    constant uint32_t& betaSlotStride [[buffer(14)]],
    constant uint32_t& kqSlotStride [[buffer(15)]],
    constant uint32_t& convSlotStride [[buffer(16)]],
    constant uint32_t& qhSlotStride [[buffer(17)]],
    constant uint32_t& outputSlotStride [[buffer(18)]],
    constant uint32_t& slots [[buffer(19)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= vHeads * vDim) return;
    if (qkDim != 128u) return;
    uint h = gid / vDim;
    uint r = gid % vDim;
    device float4* row4 = (device float4*)(state + ((uint64_t)h * vDim + r) * 128u);
    float4 row[32];
    for (uint c = 0; c < 32u; c++) row[c] = row4[c];
    for (uint slot = 0; slot < slots; slot++) {
        device const float* slotAlpha = alpha + (uint64_t)slot * alphaSlotStride;
        device const float* slotBeta = beta + (uint64_t)slot * betaSlotStride;
        device const float* slotKq = kq + (uint64_t)slot * kqSlotStride;
        device const float* slotConv = conv + (uint64_t)slot * convSlotStride;
        device const float* slotQh = qh + (uint64_t)slot * qhSlotStride;
        device float* slotOut = output + (uint64_t)slot * outputSlotStride;
        float a = slotAlpha[h];
        for (uint c = 0; c < 32u; c++) row[c] = row[c] * a;
        for (uint j = 0; j < householder; j++) {
            device const float4* kj4 = (device const float4*)(
                slotKq + (uint64_t)(h * householder + j) * 128u);
            float u = 0.0f;
            for (uint c = 0; c < 32u; c++) {
                float4 rv = row[c];
                float4 kv = kj4[c];
                u += rv.x * kv.x;
                u += rv.y * kv.y;
                u += rv.z * kv.z;
                u += rv.w * kv.w;
            }
            float delta = slotBeta[h * householder + j]
                * (slotConv[vOffset + (uint64_t)(h * householder + j) * vDim + r] - u);
            for (uint c = 0; c < 32u; c++) {
                float4 rv = row[c];
                float4 kv = kj4[c];
                rv.x += delta * kv.x;
                rv.y += delta * kv.y;
                rv.z += delta * kv.z;
                rv.w += delta * kv.w;
                row[c] = rv;
            }
        }
        device const float4* q4p = (device const float4*)(slotQh + (uint64_t)h * 128u);
        float dot = 0.0f;
        for (uint c = 0; c < 32u; c++) {
            float4 rv = row[c];
            float4 qv = q4p[c];
            dot += rv.x * qv.x;
            dot += rv.y * qv.y;
            dot += rv.z * qv.z;
            dot += rv.w * qv.w;
        }
        slotOut[gid] = dot * scale;
    }
    for (uint c = 0; c < 32u; c++) row4[c] = row[c];
}

kernel void nemo_gdp_householder(
    device float* state [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device const float* kq [[buffer(3)]],
    device const float* conv [[buffer(4)]],
    constant uint32_t& vOffset [[buffer(5)]],
    device const float* qh [[buffer(6)]],
    device float* output [[buffer(7)]],
    constant uint32_t& vHeads [[buffer(8)]],
    constant uint32_t& vDim [[buffer(9)]],
    constant uint32_t& qkDim [[buffer(10)]],
    constant uint32_t& householder [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= vHeads * vDim) return;
    uint h = gid / vDim;
    uint r = gid % vDim;
    device float* row = state + ((uint64_t)h * vDim + r) * qkDim;
    float a = alpha[h];
    for (uint c = 0; c < qkDim; c++) row[c] *= a;
    for (uint j = 0; j < householder; j++) {
        device const float* kj = kq + (uint64_t)(h * householder + j) * qkDim;
        float u = 0.0f;
        for (uint c = 0; c < qkDim; c++) u += row[c] * kj[c];
        float delta = beta[h * householder + j]
            * (conv[vOffset + (uint64_t)(h * householder + j) * vDim + r] - u);
        for (uint c = 0; c < qkDim; c++) row[c] += delta * kj[c];
    }
    device const float* q = qh + (uint64_t)h * qkDim;
    float dot = 0.0f;
    for (uint c = 0; c < qkDim; c++) dot += row[c] * q[c];
    output[gid] = dot * scale;
}

/// The GDP's gated RMSNorm: `gated = out * silu(gate)`, RMS over the head's
/// `vDim` values, `bf16(gated * inv * o_norm)`. One threadgroup per head.
kernel void nemo_gdp_gated_norm(
    device const float* output [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const uchar* normWeight [[buffer(2)]],
    constant uint64_t& normWeightOffset [[buffer(3)]],
    device float* normed [[buffer(4)]],
    constant uint32_t& vDim [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]]
) {
    uint base = h * vDim;
    float sum = 0.0f;
    for (uint i = tid; i < vDim; i += tgSize) {
        float g = output[base + i] * (gate[base + i] * (1.0f / (1.0f + exp(-gate[base + i]))));
        normed[base + i] = g;
        sum += g * g;
    }
    float total = threadgroup_reduce_sum(sum, shared, tid, tgSize);
    float inv = 1.0f / sqrt(total / (float)vDim + eps);
    for (uint i = tid; i < vDim; i += tgSize) {
        float gain = read_bf16_unaligned(normWeight + normWeightOffset + (uint64_t)(base + i) * 2u);
        normed[base + i] = nemo_round_bf16(normed[base + i] * inv * gain);
    }
}

/// The GDP's gated RMSNorm over `slots` positions, ONE THREADGROUP PER
/// (position, head) in a single dispatch.
///
/// The per-position form was one dispatch of `vHeads` threadgroups per slot --
/// 8,192 launches over a 256-position prefill. It reads only the Householder's
/// output and the gate, so it is independent per position and can sit outside
/// the recurrent loop; the three buffers are slot-major, so the slot is the
/// high part of the threadgroup index. A decode position is `slots = 1`.
kernel void nemo_gdp_gated_norm_slots(
    device const float* output [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device const uchar* normWeight [[buffer(2)]],
    constant uint64_t& normWeightOffset [[buffer(3)]],
    device float* normed [[buffer(4)]],
    constant uint32_t& vDim [[buffer(5)]],
    constant float& eps [[buffer(6)]],
    constant uint32_t& headsPerSlot [[buffer(7)]],
    constant uint32_t& slotStride [[buffer(8)]],
    constant uint32_t& slots [[buffer(9)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]]
) {
    uint slot = gid / headsPerSlot;
    if (slot >= slots) return;
    uint h = gid % headsPerSlot;
    uint base = slot * slotStride + h * vDim;
    float sum = 0.0f;
    for (uint i = tid; i < vDim; i += tgSize) {
        float g = output[base + i] * (gate[base + i] * (1.0f / (1.0f + exp(-gate[base + i]))));
        normed[base + i] = g;
        sum += g * g;
    }
    float total = threadgroup_reduce_sum(sum, shared, tid, tgSize);
    float inv = 1.0f / sqrt(total / (float)vDim + eps);
    for (uint i = tid; i < vDim; i += tgSize) {
        float gain = read_bf16_unaligned(normWeight + normWeightOffset + (uint64_t)(h * vDim + i) * 2u);
        normed[base + i] = nemo_round_bf16(normed[base + i] * inv * gain);
    }
}

/// LayerNorm with bias (the indexer's two norms).
kernel void nemo_layer_norm(
    device const float* input [[buffer(0)]],
    device const uchar* weight [[buffer(1)]],
    constant uint64_t& weightOffset [[buffer(2)]],
    device const uchar* bias [[buffer(3)]],
    constant uint64_t& biasOffset [[buffer(4)]],
    device float* output [[buffer(5)]],
    constant uint32_t& dim [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]]
) {
    float sum = 0.0f;
    for (uint i = tid; i < dim; i += tgSize) sum += input[i];
    float mean = threadgroup_reduce_sum(sum, shared, tid, tgSize) / (float)dim;
    float variance = 0.0f;
    for (uint i = tid; i < dim; i += tgSize) {
        float d = input[i] - mean;
        variance += d * d;
    }
    float var = threadgroup_reduce_sum(variance, shared, tid, tgSize) / (float)dim;
    float inv = 1.0f / sqrt(var + eps);
    for (uint i = tid; i < dim; i += tgSize) {
        float w = read_bf16_unaligned(weight + weightOffset + (uint64_t)i * 2u);
        float b = read_bf16_unaligned(bias + biasOffset + (uint64_t)i * 2u);
        output[i] = (input[i] - mean) * inv * w + b;
    }
}

/// LayerNorm with bias over `slots` positions, ONE THREADGROUP PER SLOT.
///
/// The per-position form dispatched this once per slot -- 4,096 launches over
/// a 256-position prefill (the indexer's two norms, 8 sparse blocks x 2 x
/// `slots`). Both buffers are slot-major, so the slot is a byte offset and
/// every threadgroup still owns its own reduction and its own `shared` array.
/// A decode position is `slots = 1`.
kernel void nemo_layer_norm_slots(
    device const float* input [[buffer(0)]],
    device const uchar* weight [[buffer(1)]],
    constant uint64_t& weightOffset [[buffer(2)]],
    device const uchar* bias [[buffer(3)]],
    constant uint64_t& biasOffset [[buffer(4)]],
    device float* output [[buffer(5)]],
    constant uint32_t& dim [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    constant uint32_t& stride [[buffer(8)]],
    constant uint32_t& slots [[buffer(9)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint slot [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]]
) {
    if (slot >= slots) return;
    device const float* in = input + (uint64_t)slot * stride;
    device float* out = output + (uint64_t)slot * stride;
    float sum = 0.0f;
    for (uint i = tid; i < dim; i += tgSize) sum += in[i];
    float mean = threadgroup_reduce_sum(sum, shared, tid, tgSize) / (float)dim;
    float variance = 0.0f;
    for (uint i = tid; i < dim; i += tgSize) {
        float d = in[i] - mean;
        variance += d * d;
    }
    float var = threadgroup_reduce_sum(variance, shared, tid, tgSize) / (float)dim;
    float inv = 1.0f / sqrt(var + eps);
    for (uint i = tid; i < dim; i += tgSize) {
        float w = read_bf16_unaligned(weight + weightOffset + (uint64_t)i * 2u);
        float b = read_bf16_unaligned(bias + biasOffset + (uint64_t)i * 2u);
        out[i] = (in[i] - mean) * inv * w + b;
    }
}

/// RMSNorm with a BF16 gain, output rounded to BF16 (the routed-expert norm).
kernel void nemo_rms_norm(
    device const float* input [[buffer(0)]],
    device const uchar* weight [[buffer(1)]],
    constant uint64_t& weightOffset [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint32_t& dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]]
) {
    float sum = 0.0f;
    for (uint i = tid; i < dim; i += tgSize) sum += input[i] * input[i];
    float total = threadgroup_reduce_sum(sum, shared, tid, tgSize);
    float inv = 1.0f / sqrt(total / (float)dim + eps);
    for (uint i = tid; i < dim; i += tgSize) {
        float gain = read_bf16_unaligned(weight + weightOffset + (uint64_t)i * 2u);
        output[i] = nemo_round_bf16(input[i] * inv * gain);
    }
}

/// The RMSNorm over `slots` vectors of `dim` floats, ONE THREADGROUP PER
/// POSITION in a single dispatch.
///
/// The routed norm ran once per position -- 7,168 dispatches over a
/// 256-position prefill, each one threadgroup of 256 on a 40-core GPU. Both
/// buffers are slot-major, so the slot is a byte offset and every threadgroup
/// still owns its own reduction and its own `shared` array. A decode position
/// is `slots = 1`.
kernel void nemo_rms_norm_slots(
    device const float* input [[buffer(0)]],
    device const uchar* weight [[buffer(1)]],
    constant uint64_t& weightOffset [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint32_t& dim [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant uint32_t& stride [[buffer(6)]],
    constant uint32_t& slots [[buffer(7)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint slot [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]]
) {
    if (slot >= slots) return;
    device const float* in = input + (uint64_t)slot * stride;
    device float* out = output + (uint64_t)slot * stride;
    float sum = 0.0f;
    for (uint i = tid; i < dim; i += tgSize) sum += in[i] * in[i];
    float total = threadgroup_reduce_sum(sum, shared, tid, tgSize);
    float inv = 1.0f / sqrt(total / (float)dim + eps);
    for (uint i = tid; i < dim; i += tgSize) {
        float gain = read_bf16_unaligned(weight + weightOffset + (uint64_t)i * 2u);
        out[i] = nemo_round_bf16(in[i] * inv * gain);
    }
}

/// The clamped squared ReLU, in place: `bf16(relu(clampScale * tanh(x /
/// clampScale))^2)`. The rounding is at the OUTPUT, which is what the
/// reference's `_clamped_relu2_kernel` does.
kernel void nemo_clamped_relu2(
    device float* values [[buffer(0)]],
    constant uint32_t& count [[buffer(1)]],
    constant float& clampScale [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float clamped = clampScale * tanh(values[gid] / clampScale);
    float relu = max(0.0f, clamped);
    values[gid] = nemo_round_bf16(relu * relu);
}

/// The clamped squared ReLU over `slots` vectors of `count` floats, in place,
/// in ONE dispatch.
///
/// The shared expert and the dense FFN each apply this once per position --
/// 8,192 dispatches over a 256-position prefill. The vectors are independent
/// and the buffer is slot-major, so the slot is the high part of the flat
/// index. A decode position is `slots = 1`.
kernel void nemo_clamped_relu2_slots(
    device float* values [[buffer(0)]],
    constant uint32_t& count [[buffer(1)]],
    constant float& clampScale [[buffer(2)]],
    constant uint32_t& stride [[buffer(3)]],
    constant uint32_t& slots [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint slot = gid / count;
    if (slot >= slots) return;
    uint i = gid % count;
    uint64_t index = (uint64_t)slot * stride + i;
    float clamped = clampScale * tanh(values[index] / clampScale);
    float relu = max(0.0f, clamped);
    values[index] = nemo_round_bf16(relu * relu);
}

/// The indexer's causal scores: `sum_h ReLU(q_h . k_p) * (w_h * weightsScale)`.
kernel void nemo_indexer_scores(
    device const float* indexerQ [[buffer(0)]],
    device const float* indexerK [[buffer(1)]],
    device const float* indexerW [[buffer(2)]],
    constant uint32_t& nHeads [[buffer(3)]],
    constant uint32_t& headDim [[buffer(4)]],
    constant uint32_t& count [[buffer(5)]],
    constant float& weightsScale [[buffer(6)]],
    device float* scores [[buffer(7)]],
    uint p [[thread_position_in_grid]]
) {
    if (p >= count) return;
    device const float* k = indexerK + (uint64_t)p * headDim;
    float total = 0.0f;
    for (uint h = 0; h < nHeads; h++) {
        device const float* q = indexerQ + (uint64_t)h * headDim;
        float dot = 0.0f;
        for (uint d = 0; d < headDim; d++) dot += q[d] * k[d];
        total += max(0.0f, dot) * (indexerW[h] * weightsScale);
    }
    scores[p] = total;
}

/// The sparse attention's logits over the selected rows, one thread per
/// (head, selected row).
kernel void nemo_sparse_attention_scores(
    device const float* q [[buffer(0)]],
    device const float* kCache [[buffer(1)]],
    device const int* selected [[buffer(2)]],
    constant uint32_t& nHeads [[buffer(3)]],
    constant uint32_t& headDim [[buffer(4)]],
    constant uint32_t& selectedCount [[buffer(5)]],
    constant float& scale [[buffer(6)]],
    device float* logits [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    // `selectedCount` is a runtime constant: dividing by zero is undefined in
    // MSL (the guard on `h` came AFTER the division), so an empty selection
    // returned garbage or trapped. Nothing to score when it is zero.
    if (selectedCount == 0u) return;
    uint h = gid / selectedCount;
    uint i = gid % selectedCount;
    if (h >= nHeads) return;
    uint p = (uint)selected[i];
    device const float* qh = q + (uint64_t)h * headDim;
    device const float* kp = kCache + (uint64_t)p * headDim;
    float dot = 0.0f;
    for (uint d = 0; d < headDim; d++) dot += qh[d] * kp[d];
    logits[(uint64_t)h * selectedCount + i] = dot * scale;
}

/// Row-wise softmax, one threadgroup per row.
kernel void nemo_softmax_rows(
    device float* values [[buffer(0)]],
    constant uint32_t& count [[buffer(1)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]]
) {
    device float* rowValues = values + (uint64_t)row * count;
    float localMax = -INFINITY;
    for (uint i = tid; i < count; i += tgSize) localMax = max(localMax, rowValues[i]);
    float maxValue = threadgroup_reduce_max(localMax, shared, tid, tgSize);
    float localSum = 0.0f;
    for (uint i = tid; i < count; i += tgSize) {
        float e = exp(rowValues[i] - maxValue);
        rowValues[i] = e;
        localSum += e;
    }
    float total = threadgroup_reduce_sum(localSum, shared, tid, tgSize);
    float inv = 1.0f / total;
    for (uint i = tid; i < count; i += tgSize) rowValues[i] *= inv;
}

/// The sparse attention's weighted sum of the selected V rows, one thread per
/// (head, dim).
kernel void nemo_sparse_attention_values(
    device const float* weights [[buffer(0)]],
    device const float* vCache [[buffer(1)]],
    device const int* selected [[buffer(2)]],
    constant uint32_t& nHeads [[buffer(3)]],
    constant uint32_t& headDim [[buffer(4)]],
    constant uint32_t& selectedCount [[buffer(5)]],
    device float* attention [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint h = gid / headDim;
    uint d = gid % headDim;
    if (h >= nHeads) return;
    device const float* w = weights + (uint64_t)h * selectedCount;
    float total = 0.0f;
    for (uint i = 0; i < selectedCount; i++) {
        uint p = (uint)selected[i];
        total += w[i] * vCache[(uint64_t)p * headDim + d];
    }
    attention[(uint64_t)h * headDim + d] = total;
}

/// The sparse attention's weighted sum of the selected V rows, one threadgroup
/// per (head, dim) with the lanes striding the selected rows.
///
/// `nemo_sparse_attention_values` gives one thread a whole (head, dim) output:
/// 16 heads x 256 dims = 4,096 threads, each looping over every selected row
/// (2,048 at the published top-k) with a dependent load per iteration, and a
/// warp's lanes are then a full row apart. Measured isolated at 186 GB/s on a
/// GPU that does 550 GB/s on a coalesced GEMV.
///
/// Here a threadgroup owns one (head, dim) and lane l takes rows l, l + lanes,
/// ... so a warp reads 32 adjacent selected rows' same column -- one sector per
/// lane instead of 32 sectors per 32 bytes requested -- and the partials reduce
/// with one `simd_sum` plus a lane-0 pass. Buffer indices match the one-thread
/// form.
///
/// Grid: (nHeads * headDim, 1, 1), one threadgroup per output element.
/// `[[threadgroup(0)]]` needs one float per 32 lanes.
kernel void nemo_sparse_attention_values_rows(
    device const float* weights [[buffer(0)]],
    device const float* vCache [[buffer(1)]],
    device const int* selected [[buffer(2)]],
    constant uint32_t& nHeads [[buffer(3)]],
    constant uint32_t& headDim [[buffer(4)]],
    constant uint32_t& selectedCount [[buffer(5)]],
    device float* attention [[buffer(6)]],
    threadgroup float* partials [[threadgroup(0)]],
    uint gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    uint h = gid / headDim;
    uint d = gid % headDim;
    if (h >= nHeads) return;
    device const float* w = weights + (uint64_t)h * selectedCount;
    float total = 0.0f;
    for (uint i = lane; i < selectedCount; i += laneCount) {
        uint p = (uint)selected[i];
        total += w[i] * vCache[(uint64_t)p * headDim + d];
    }
    float warpTotal = simd_sum(total);
    if (laneInSimd == 0u) partials[simdIdx] = warpTotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        float sum = 0.0f;
        for (uint32_t g = 0; g < simdCount; ++g) sum += partials[g];
        attention[(uint64_t)h * headDim + d] = sum;
    }
}

/// Copies `count` floats from `source` to `destination + destinationOffset`.
kernel void nemo_store_row(
    device const float* source [[buffer(0)]],
    device float* destination [[buffer(1)]],
    constant uint32_t& destinationOffset [[buffer(2)]],
    constant uint32_t& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    destination[destinationOffset + gid] = source[gid];
}

/// `slots` rows of `count` floats copied in ONE dispatch: row `slot` goes from
/// `source + slot * sourceSlotStride` to
/// `destination + destinationOffset + slot * destinationSlotStride`.
///
/// The sparse block writes three cache rows per position (K, V and the
/// indexer's K) -- 13,312 dispatches over a 256-position prefill, one per row
/// per position. The rows are independent (each position's destination is its
/// own cache row), so the slot is the high part of the flat index and the
/// arithmetic is a copy either way. A decode position is `slots = 1`.
kernel void nemo_store_rows(
    device const float* source [[buffer(0)]],
    device float* destination [[buffer(1)]],
    constant uint32_t& destinationOffset [[buffer(2)]],
    constant uint32_t& count [[buffer(3)]],
    constant uint32_t& sourceSlotStride [[buffer(4)]],
    constant uint32_t& destinationSlotStride [[buffer(5)]],
    constant uint32_t& slots [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint slot = gid / count;
    if (slot >= slots) return;
    uint i = gid % count;
    destination[destinationOffset + (uint64_t)slot * destinationSlotStride + i] =
        source[(uint64_t)slot * sourceSlotStride + i];
}

/// The MoE router: `scores = sigmoid(logits)`, `keys = scores + bias`, take the
/// top `k` by (key desc, index asc), renormalize the SELECTED scores and scale
/// by `routedScale`.
///
/// The selection is a PARALLEL argmax over the threadgroup, one round per rank.
/// The one-thread form this replaces ran `topK * numExperts` comparisons on a
/// single lane against threadgroup memory -- 5,120 dependent loads for the
/// published 512 experts and top-10 -- and measured 0.208 ms per call, i.e.
/// 5.8 ms of a decode position across the 28 MoE blocks. Each round now scans
/// the experts strided across the lanes, reduces with `simd_max` on the key and
/// `simd_min` on the index among the lanes that hold it, and strikes the winner
/// out of `keys` before the next round.
///
/// The tie-break is the host's total order exactly: a tie picks the LOWER
/// expert index, which `simd_min` over `key == bestKey` gives without needing
/// the lower lane to win.
///
/// `[[threadgroup(0)]]` needs `2 * numExperts` floats for the scores and keys,
/// plus 32 floats and 32 uints for the cross-warp reduction.
kernel void nemo_moe_router(
    device const float* logits [[buffer(0)]],
    device const float* biases [[buffer(1)]],
    constant uint64_t& biasOffset [[buffer(2)]],
    device int* selected [[buffer(3)]],
    device float* weights [[buffer(4)]],
    constant uint32_t& numExperts [[buffer(5)]],
    constant uint32_t& topK [[buffer(6)]],
    constant float& routedScale [[buffer(7)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float* scores = shared;
    threadgroup float* keys = shared + numExperts;
    threadgroup float* warpKey = keys + numExperts;
    threadgroup uint* warpIndex = (threadgroup uint*)(warpKey + 32);
    device const uchar* biasBytes = (device const uchar*)biases + biasOffset;
    for (uint e = tid; e < numExperts; e += tgSize) {
        float s = 1.0f / (1.0f + exp(-logits[e]));
        scores[e] = s;
        // Byte-addressed, unaligned: the router bias is an F32 tensor at a
        // safetensors offset that need not be 4-byte aligned.
        keys[e] = s + read_f32_unaligned(biasBytes + (uint64_t)e * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t simdCount = (tgSize + 31u) / 32u;
    uint32_t count = min(topK, numExperts);
    float weightSum = 0.0f;
    for (uint i = 0; i < count; i++) {
        // Each lane's best over its strided slice, with the same comparison the
        // one-thread scan used so a NaN never wins and a tie takes the lower id.
        float bestKey = -INFINITY;
        uint bestIndex = 0xFFFFFFFFu;
        for (uint e = tid; e < numExperts; e += tgSize) {
            float key = keys[e];
            if (key > bestKey || (key == bestKey && e < bestIndex)) {
                bestKey = key;
                bestIndex = e;
            }
        }
        float laneKey = simd_max(bestKey);
        uint laneIndex = simd_min(bestKey == laneKey ? bestIndex : 0xFFFFFFFFu);
        if (laneInSimd == 0u) {
            warpKey[simdIdx] = laneKey;
            warpIndex[simdIdx] = laneIndex;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float topKey = -INFINITY;
            uint topIndex = 0xFFFFFFFFu;
            for (uint w = 0; w < simdCount; w++) {
                float key = warpKey[w];
                uint index = warpIndex[w];
                if (key > topKey || (key == topKey && index < topIndex)) {
                    topKey = key;
                    topIndex = index;
                }
            }
            // Every remaining candidate was unusable (no finite key at all), so
            // the sentinel is all the reduction could return. It must not reach
            // the caller as an expert index: expert 0 is in range and
            // deterministic, and the weights stay 0 below.
            if (topIndex == 0xFFFFFFFFu) topIndex = 0u;
            selected[i] = (int)topIndex;
            weightSum += scores[topIndex];
            keys[topIndex] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        for (uint i = 0; i < count; i++) {
            weights[i] = scores[selected[i]] / weightSum * routedScale;
        }
    }
}

/// The MoE router over a whole BLOCK of positions: ONE THREADGROUP PER SLOT.
///
/// The per-position form dispatched this once per slot with a single
/// threadgroup -- 7,168 launches over a 256-position prefill, each one two
/// warps on a 40-core GPU. The selection is independent per position (the
/// logits are slot-major and the bias is shared), so `slots` threadgroups in
/// one dispatch is the same arithmetic: every threadgroup still owns its own
/// `scores`/`keys` staging and its own reduction, and the slot is a byte
/// offset into the three slot-major buffers.
///
/// `[[threadgroup(0)]]` is per threadgroup, so the staging length is the same
/// 2 * numExperts floats plus the 32 + 32 cross-warp reduction as before.
kernel void nemo_moe_router_slots(
    device const float* logits [[buffer(0)]],
    device const float* biases [[buffer(1)]],
    constant uint64_t& biasOffset [[buffer(2)]],
    device int* selected [[buffer(3)]],
    device float* weights [[buffer(4)]],
    constant uint32_t& numExperts [[buffer(5)]],
    constant uint32_t& topK [[buffer(6)]],
    constant float& routedScale [[buffer(7)]],
    constant uint32_t& logitsSlotStride [[buffer(8)]],
    constant uint32_t& selectedSlotStride [[buffer(9)]],
    constant uint32_t& weightsSlotStride [[buffer(10)]],
    constant uint32_t& slots [[buffer(11)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint slot [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgSize [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (slot >= slots) return;
    device const float* slotLogits = logits + (uint64_t)slot * logitsSlotStride;
    device int* slotSelected = selected + (uint64_t)slot * selectedSlotStride;
    device float* slotWeights = weights + (uint64_t)slot * weightsSlotStride;
    threadgroup float* scores = shared;
    threadgroup float* keys = shared + numExperts;
    threadgroup float* warpKey = keys + numExperts;
    threadgroup uint* warpIndex = (threadgroup uint*)(warpKey + 32);
    device const uchar* biasBytes = (device const uchar*)biases + biasOffset;
    for (uint e = tid; e < numExperts; e += tgSize) {
        float s = 1.0f / (1.0f + exp(-slotLogits[e]));
        scores[e] = s;
        // Byte-addressed, unaligned (see nemo_moe_router).
        keys[e] = s + read_f32_unaligned(biasBytes + (uint64_t)e * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint32_t simdCount = (tgSize + 31u) / 32u;
    uint32_t count = min(topK, numExperts);
    float weightSum = 0.0f;
    for (uint i = 0; i < count; i++) {
        float bestKey = -INFINITY;
        uint bestIndex = 0xFFFFFFFFu;
        for (uint e = tid; e < numExperts; e += tgSize) {
            float key = keys[e];
            if (key > bestKey || (key == bestKey && e < bestIndex)) {
                bestKey = key;
                bestIndex = e;
            }
        }
        float laneKey = simd_max(bestKey);
        uint laneIndex = simd_min(bestKey == laneKey ? bestIndex : 0xFFFFFFFFu);
        if (laneInSimd == 0u) {
            warpKey[simdIdx] = laneKey;
            warpIndex[simdIdx] = laneIndex;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float topKey = -INFINITY;
            uint topIndex = 0xFFFFFFFFu;
            for (uint w = 0; w < simdCount; w++) {
                float key = warpKey[w];
                uint index = warpIndex[w];
                if (key > topKey || (key == topKey && index < topIndex)) {
                    topKey = key;
                    topIndex = index;
                }
            }
            if (topIndex == 0xFFFFFFFFu) topIndex = 0u;
            slotSelected[i] = (int)topIndex;
            weightSum += scores[topIndex];
            keys[topIndex] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        for (uint i = 0; i < count; i++) {
            slotWeights[i] = scores[slotSelected[i]] / weightSum * routedScale;
        }
    }
}

/// MXFP4 GEMV: `y[row] = dot(W[row], x)`, W packed two nibbles per byte with
/// one e8m0 scale per 32 logical columns.
kernel void nemo_mxfp4_gemv(
    device const uchar* weight [[buffer(0)]],
    device const uchar* scale [[buffer(1)]],
    device const float* input [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    uint row [[thread_position_in_grid]]
) {
    if (row >= outDim) return;
    // The block rule is 32 logical columns: a width that is not a multiple of
    // 32 has no e8m0 scale for its tail, and `inDim / 32` silently dropped it.
    // The config refuses such a width; this is the kernel's own guard.
    if (inDim % 32u != 0u) return;
    uint blocks = inDim / 32u;
    uint bytesPerRow = inDim / 2u;
    device const uchar* w = weight + weightOffset + (uint64_t)row * bytesPerRow;
    device const uchar* s = scale + scaleOffset + (uint64_t)row * blocks;
    float total = 0.0f;
    for (uint b = 0; b < blocks; b++) {
        float blockScale = decode_e8m0_scale(s[b]);
        uint baseByte = b * 16u;
        uint baseValue = b * 32u;
        float blockDot = 0.0f;
        for (uint i = 0; i < 16u; i++) {
            uchar packed = w[baseByte + i];
            blockDot += dsv41_unpack_e2m1(packed & 0x0F) * input[baseValue + i * 2u];
            blockDot += dsv41_unpack_e2m1((packed >> 4) & 0x0F) * input[baseValue + i * 2u + 1u];
        }
        total += blockDot * blockScale;
    }
    output[row] = total;
}

/// MXFP4 down projection accumulate: `y[row] += routingWeight * dot(W[row], x)`.
kernel void nemo_mxfp4_down_accumulate(
    device const uchar* weight [[buffer(0)]],
    device const uchar* scale [[buffer(1)]],
    device const float* input [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    constant float& routingWeight [[buffer(8)]],
    uint row [[thread_position_in_grid]]
) {
    if (row >= outDim) return;
    uint blocks = inDim / 32u;
    uint bytesPerRow = inDim / 2u;
    device const uchar* w = weight + weightOffset + (uint64_t)row * bytesPerRow;
    device const uchar* s = scale + scaleOffset + (uint64_t)row * blocks;
    float total = 0.0f;
    for (uint b = 0; b < blocks; b++) {
        float blockScale = decode_e8m0_scale(s[b]);
        uint baseByte = b * 16u;
        uint baseValue = b * 32u;
        float blockDot = 0.0f;
        for (uint i = 0; i < 16u; i++) {
            uchar packed = w[baseByte + i];
            blockDot += dsv41_unpack_e2m1(packed & 0x0F) * input[baseValue + i * 2u];
            blockDot += dsv41_unpack_e2m1((packed >> 4) & 0x0F) * input[baseValue + i * 2u + 1u];
        }
        total += blockDot * blockScale;
    }
    output[row] += routingWeight * total;
}


/// Reads four consecutive bytes without assuming alignment.
///
/// The checkpoint's tensor offsets are only 2-byte aligned (the safetensors
/// header puts `layers.12.experts.0.w1.weight` at 4371083914, i.e. 10 mod 16),
/// so a direct `uchar4*` load from a row base would be misaligned and read
/// garbage on Apple GPUs -- the same trap `load_ushort4_unaligned` documents.
inline uchar4 nemo_load_uchar4_unaligned(device const uchar* p) {
    return uchar4(p[0], p[1], p[2], p[3]);
}

/// One MXFP4 block's dot product: 16 packed bytes (32 values, low nibble =
/// even index) against 32 input floats, scaled by the block's e8m0 byte.
///
/// Two accumulator pairs, because the 32 products of a block are a dependent
/// chain in one register otherwise -- the defect the attention dot paid for
/// (`Benchmarks/PERF_FINDINGS.md`, "DSV4.1 #17").
inline float nemo_mxfp4_block_dot(
    device const uchar* w, device const float* x, uchar scaleByte
) {
    uchar4 b0 = nemo_load_uchar4_unaligned(w + 0);
    uchar4 b1 = nemo_load_uchar4_unaligned(w + 4);
    uchar4 b2 = nemo_load_uchar4_unaligned(w + 8);
    uchar4 b3 = nemo_load_uchar4_unaligned(w + 12);
    float a0 = 0.0f;
    float a1 = 0.0f;
    a0 += dsv41_unpack_e2m1(b0.x & 0x0F) * x[0];
    a1 += dsv41_unpack_e2m1((b0.x >> 4) & 0x0F) * x[1];
    a0 += dsv41_unpack_e2m1(b0.y & 0x0F) * x[2];
    a1 += dsv41_unpack_e2m1((b0.y >> 4) & 0x0F) * x[3];
    a0 += dsv41_unpack_e2m1(b0.z & 0x0F) * x[4];
    a1 += dsv41_unpack_e2m1((b0.z >> 4) & 0x0F) * x[5];
    a0 += dsv41_unpack_e2m1(b0.w & 0x0F) * x[6];
    a1 += dsv41_unpack_e2m1((b0.w >> 4) & 0x0F) * x[7];
    a0 += dsv41_unpack_e2m1(b1.x & 0x0F) * x[8];
    a1 += dsv41_unpack_e2m1((b1.x >> 4) & 0x0F) * x[9];
    a0 += dsv41_unpack_e2m1(b1.y & 0x0F) * x[10];
    a1 += dsv41_unpack_e2m1((b1.y >> 4) & 0x0F) * x[11];
    a0 += dsv41_unpack_e2m1(b1.z & 0x0F) * x[12];
    a1 += dsv41_unpack_e2m1((b1.z >> 4) & 0x0F) * x[13];
    a0 += dsv41_unpack_e2m1(b1.w & 0x0F) * x[14];
    a1 += dsv41_unpack_e2m1((b1.w >> 4) & 0x0F) * x[15];
    a0 += dsv41_unpack_e2m1(b2.x & 0x0F) * x[16];
    a1 += dsv41_unpack_e2m1((b2.x >> 4) & 0x0F) * x[17];
    a0 += dsv41_unpack_e2m1(b2.y & 0x0F) * x[18];
    a1 += dsv41_unpack_e2m1((b2.y >> 4) & 0x0F) * x[19];
    a0 += dsv41_unpack_e2m1(b2.z & 0x0F) * x[20];
    a1 += dsv41_unpack_e2m1((b2.z >> 4) & 0x0F) * x[21];
    a0 += dsv41_unpack_e2m1(b2.w & 0x0F) * x[22];
    a1 += dsv41_unpack_e2m1((b2.w >> 4) & 0x0F) * x[23];
    a0 += dsv41_unpack_e2m1(b3.x & 0x0F) * x[24];
    a1 += dsv41_unpack_e2m1((b3.x >> 4) & 0x0F) * x[25];
    a0 += dsv41_unpack_e2m1(b3.y & 0x0F) * x[26];
    a1 += dsv41_unpack_e2m1((b3.y >> 4) & 0x0F) * x[27];
    a0 += dsv41_unpack_e2m1(b3.z & 0x0F) * x[28];
    a1 += dsv41_unpack_e2m1((b3.z >> 4) & 0x0F) * x[29];
    a0 += dsv41_unpack_e2m1(b3.w & 0x0F) * x[30];
    a1 += dsv41_unpack_e2m1((b3.w >> 4) & 0x0F) * x[31];
    return (a0 + a1) * decode_e8m0_scale(scaleByte);
}

/// MXFP4 GEMV, one threadgroup per output row.
///
/// `nemo_mxfp4_gemv` gives one thread a whole output row, so the grid is only
/// `outDim` threads tall: 4,096 for an expert's w1 and 768 for its w2, i.e. 16
/// and 3 threadgroups of 256 on a 40-core GPU. A warp's lanes are then a full
/// row apart, so 32 lanes touch 32 sectors per 32 bytes requested, and each
/// thread walks its whole row as one dependent chain (128 blocks for w2).
/// Measured isolated on the published checkpoint: w1 65 GB/s, w2 17 GB/s,
/// against 550 GB/s for the same GPU on `bf16_gemv_rows`.
///
/// Here a threadgroup owns one output row and lane `l` takes blocks `l,
/// l + lanes, ...`, so a warp reads 32 adjacent 16-byte blocks -- one 512-byte
/// window per step -- and the partials reduce with one `simd_sum` plus a
/// lane-0 pass. Buffer indices match the one-thread form, so a caller swaps the
/// pipeline and the dispatch shape and nothing else.
///
/// Grid: (outDim, 1, 1), one threadgroup per output row. `[[threadgroup(0)]]`
/// needs one float per 32 lanes.
kernel void nemo_mxfp4_gemv_rows(
    device const uchar* weight [[buffer(0)]],
    device const uchar* scale [[buffer(1)]],
    device const float* input [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    threadgroup float* partials [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (row >= outDim || (inDim % 32u) != 0u) return;
    uint blocks = inDim / 32u;
    uint bytesPerRow = inDim / 2u;
    device const uchar* w = weight + weightOffset + (uint64_t)row * bytesPerRow;
    device const uchar* s = scale + scaleOffset + (uint64_t)row * blocks;
    float total = 0.0f;
    for (uint b = lane; b < blocks; b += laneCount) {
        total += nemo_mxfp4_block_dot(w + b * 16u, input + b * 32u, s[b]);
    }
    float warpTotal = simd_sum(total);
    if (laneInSimd == 0u) partials[simdIdx] = warpTotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        float sum = 0.0f;
        for (uint32_t g = 0; g < simdCount; ++g) sum += partials[g];
        output[row] = sum;
    }
}

/// The MXFP4 block dot with the weight bytes ALREADY in registers.
///
/// `nemo_mxfp4_block_dot` loads the 16 weight bytes itself. The slot kernels
/// below read one weight block for up to eight positions, so the load is
/// hoisted out of the slot loop and this is the arithmetic half. The
/// accumulation order is `nemo_mxfp4_block_dot`'s exactly -- two accumulator
/// pairs, low nibble first -- so a slot's result is bit-identical to the
/// per-position kernel's (verified 0/32,768 differ for slot counts 1..8).
inline float nemo_mxfp4_block_dot_loaded(
    uchar4 b0, uchar4 b1, uchar4 b2, uchar4 b3,
    device const float* x, uchar scaleByte
) {
    float a0 = 0.0f;
    float a1 = 0.0f;
    a0 += dsv41_unpack_e2m1(b0.x & 0x0F) * x[0];
    a1 += dsv41_unpack_e2m1((b0.x >> 4) & 0x0F) * x[1];
    a0 += dsv41_unpack_e2m1(b0.y & 0x0F) * x[2];
    a1 += dsv41_unpack_e2m1((b0.y >> 4) & 0x0F) * x[3];
    a0 += dsv41_unpack_e2m1(b0.z & 0x0F) * x[4];
    a1 += dsv41_unpack_e2m1((b0.z >> 4) & 0x0F) * x[5];
    a0 += dsv41_unpack_e2m1(b0.w & 0x0F) * x[6];
    a1 += dsv41_unpack_e2m1((b0.w >> 4) & 0x0F) * x[7];
    a0 += dsv41_unpack_e2m1(b1.x & 0x0F) * x[8];
    a1 += dsv41_unpack_e2m1((b1.x >> 4) & 0x0F) * x[9];
    a0 += dsv41_unpack_e2m1(b1.y & 0x0F) * x[10];
    a1 += dsv41_unpack_e2m1((b1.y >> 4) & 0x0F) * x[11];
    a0 += dsv41_unpack_e2m1(b1.z & 0x0F) * x[12];
    a1 += dsv41_unpack_e2m1((b1.z >> 4) & 0x0F) * x[13];
    a0 += dsv41_unpack_e2m1(b1.w & 0x0F) * x[14];
    a1 += dsv41_unpack_e2m1((b1.w >> 4) & 0x0F) * x[15];
    a0 += dsv41_unpack_e2m1(b2.x & 0x0F) * x[16];
    a1 += dsv41_unpack_e2m1((b2.x >> 4) & 0x0F) * x[17];
    a0 += dsv41_unpack_e2m1(b2.y & 0x0F) * x[18];
    a1 += dsv41_unpack_e2m1((b2.y >> 4) & 0x0F) * x[19];
    a0 += dsv41_unpack_e2m1(b2.z & 0x0F) * x[20];
    a1 += dsv41_unpack_e2m1((b2.z >> 4) & 0x0F) * x[21];
    a0 += dsv41_unpack_e2m1(b2.w & 0x0F) * x[22];
    a1 += dsv41_unpack_e2m1((b2.w >> 4) & 0x0F) * x[23];
    a0 += dsv41_unpack_e2m1(b3.x & 0x0F) * x[24];
    a1 += dsv41_unpack_e2m1((b3.x >> 4) & 0x0F) * x[25];
    a0 += dsv41_unpack_e2m1(b3.y & 0x0F) * x[26];
    a1 += dsv41_unpack_e2m1((b3.y >> 4) & 0x0F) * x[27];
    a0 += dsv41_unpack_e2m1(b3.z & 0x0F) * x[28];
    a1 += dsv41_unpack_e2m1((b3.z >> 4) & 0x0F) * x[29];
    a0 += dsv41_unpack_e2m1(b3.w & 0x0F) * x[30];
    a1 += dsv41_unpack_e2m1((b3.w >> 4) & 0x0F) * x[31];
    return (a0 + a1) * decode_e8m0_scale(scaleByte);
}

/// The MXFP4 GEMV over a block of positions, weight-stationary, for a
/// COMPILE-TIME slot count.
///
/// `nemo_mxfp4_gemv_rows` gives a threadgroup one output row for ONE position,
/// so a block of eight positions reads the same expert's weight row eight
/// times. A block of eight positions shares 41.3% of its (block, expert) pairs
/// (`NemoChonkExpertReuseTests`).
///
/// In situ the win is 1.016x of the blocked prefill rather than the isolated
/// 1.19-1.48x: the per-position kernel's re-reads of the same expert are L2
/// hits (1.14x a cold read, measured), so this saves dispatch count and
/// almost no DRAM. The routed experts are 40.2% of the wall, measured by
/// skipping them (`skipsRoutedExperts`), not the 61% a stage label covering
/// the whole MoE body suggested.
///
/// Here a threadgroup owns one output row and streams it ONCE for every
/// position in the block that routes to this expert. `slotIndices` names those
/// positions (their place in the slot-major working buffers) and `S` is how
/// many there are. The accumulation order is `nemo_mxfp4_gemv_rows`'s exactly
/// -- the same per-block dot, the same `simd_sum` and the same lane-0 pass --
/// so a slot's output is bit-identical to the per-position kernel's.
///
/// `S` is a template parameter rather than a runtime `slotCount` because the
/// runtime form is SLOWER than the per-position kernel at one slot (0.68x):
/// the eight `if (i < slotCount)` guards are in the inner loop and the
/// accumulator array does not stay in registers. With `S` known the guards
/// vanish, the loop unrolls, and the weight load hoists out of the slot loop
/// -- measured 1.19-1.48x (w1) and 0.99-1.58x (w2) over the per-position
/// kernel for slot counts 1..8, so the host dispatches this form at EVERY
/// count and the per-position kernel is left for the dense projections.
///
/// Buffer indices 0-7 match `nemo_mxfp4_gemv_rows`; `slotIndices` is 8.
/// `[[threadgroup(0)]]` needs `S` floats per 32 lanes.
///
/// Grid: (outDim, 1, 1), one threadgroup per output row.
template <int S>
inline void nemo_mxfp4_gemv_slots_t(
    device const uchar* weight, device const uchar* scale,
    device const float* input, device float* output,
    uint64_t weightOffset, uint64_t scaleOffset,
    uint32_t inDim, uint32_t outDim,
    device const int* slotIndices,
    threadgroup float* partials,
    uint row, uint lane, uint laneCount, uint laneInSimd, uint simdIdx
) {
    if (row >= outDim || (inDim % 32u) != 0u) return;
    uint blocks = inDim / 32u;
    uint bytesPerRow = inDim / 2u;
    device const uchar* w = weight + weightOffset + (uint64_t)row * bytesPerRow;
    device const uchar* s = scale + scaleOffset + (uint64_t)row * blocks;
    // One accumulator per slot, and the slot indices in registers: both are
    // indexed by the compile-time bound, so both stay in registers.
    float acc[S];
    int index[S];
    for (int i = 0; i < S; i++) { acc[i] = 0.0f; index[i] = slotIndices[i]; }
    for (uint b = lane; b < blocks; b += laneCount) {
        device const uchar* wb = w + b * 16u;
        uchar4 b0 = nemo_load_uchar4_unaligned(wb + 0);
        uchar4 b1 = nemo_load_uchar4_unaligned(wb + 4);
        uchar4 b2 = nemo_load_uchar4_unaligned(wb + 8);
        uchar4 b3 = nemo_load_uchar4_unaligned(wb + 12);
        uchar sc = s[b];
        uint32_t xb = b * 32u;
        for (int i = 0; i < S; i++) {
            acc[i] += nemo_mxfp4_block_dot_loaded(
                b0, b1, b2, b3, input + (uint64_t)index[i] * inDim + xb, sc);
        }
    }
    for (int i = 0; i < S; i++) {
        float warpTotal = simd_sum(acc[i]);
        if (laneInSimd == 0u) partials[simdIdx * S + i] = warpTotal;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        for (int i = 0; i < S; i++) {
            float sum = 0.0f;
            for (uint32_t g = 0; g < simdCount; ++g) sum += partials[g * S + i];
            output[(uint64_t)index[i] * outDim + row] = sum;
        }
    }
}

/// The MXFP4 down projection over a block of positions, weight-stationary,
/// written to a PER-GROUP partial row:
/// `partial[group * 8 + slot] = slotWeight[i] * dot(W[row], x[slot])`.
///
/// The same shape as `nemo_mxfp4_gemv_slots_t`, with the per-position routing
/// weight read from `slotWeights` (buffer 9) so one weight read serves every
/// position in the block that routes to this expert. Buffer indices 0-8 match
/// `nemo_mxfp4_gemv_slots_t`; `slotWeights` is 9 and `group` is 10. The
/// per-slot partials are summed by `nemo_mxfp4_group_reduce` in the slot's
/// router-selection order, which is what makes the slot schedule's
/// accumulation order the per-position kernel's for every slot count.
template <int S>
inline void nemo_mxfp4_down_accumulate_slots_t(
    device const uchar* weight, device const uchar* scale,
    device const float* input, device float* output,
    uint64_t weightOffset, uint64_t scaleOffset,
    uint32_t inDim, uint32_t outDim,
    device const int* slotIndices, device const float* slotWeights,
    uint32_t group,
    threadgroup float* partials,
    uint row, uint lane, uint laneCount, uint laneInSimd, uint simdIdx
) {
    if (row >= outDim || (inDim % 32u) != 0u) return;
    uint blocks = inDim / 32u;
    uint bytesPerRow = inDim / 2u;
    device const uchar* w = weight + weightOffset + (uint64_t)row * bytesPerRow;
    device const uchar* s = scale + scaleOffset + (uint64_t)row * blocks;
    float acc[S];
    int index[S];
    float slotWeight[S];
    for (int i = 0; i < S; i++) {
        acc[i] = 0.0f; index[i] = slotIndices[i]; slotWeight[i] = slotWeights[i];
    }
    for (uint b = lane; b < blocks; b += laneCount) {
        device const uchar* wb = w + b * 16u;
        uchar4 b0 = nemo_load_uchar4_unaligned(wb + 0);
        uchar4 b1 = nemo_load_uchar4_unaligned(wb + 4);
        uchar4 b2 = nemo_load_uchar4_unaligned(wb + 8);
        uchar4 b3 = nemo_load_uchar4_unaligned(wb + 12);
        uchar sc = s[b];
        uint32_t xb = b * 32u;
        for (int i = 0; i < S; i++) {
            acc[i] += nemo_mxfp4_block_dot_loaded(
                b0, b1, b2, b3, input + (uint64_t)index[i] * inDim + xb, sc);
        }
    }
    for (int i = 0; i < S; i++) {
        float warpTotal = simd_sum(acc[i]);
        if (laneInSimd == 0u) partials[simdIdx * S + i] = warpTotal;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        for (int i = 0; i < S; i++) {
            float sum = 0.0f;
            for (uint32_t g = 0; g < simdCount; ++g) sum += partials[g * S + i];
            output[(uint64_t)(group * 8u + index[i]) * outDim + row] =
                slotWeight[i] * sum;
        }
    }
}

/// One kernel per slot count, 1..8. The host picks by the number of positions
/// in the block that route to the expert, which it already has from the
/// router's readback.
#define NEMO_MXFP4_SLOTS_KERNEL(NAME, S) \
kernel void NAME( \
    device const uchar* weight [[buffer(0)]], \
    device const uchar* scale [[buffer(1)]], \
    device const float* input [[buffer(2)]], \
    device float* output [[buffer(3)]], \
    constant uint64_t& weightOffset [[buffer(4)]], \
    constant uint64_t& scaleOffset [[buffer(5)]], \
    constant uint32_t& inDim [[buffer(6)]], \
    constant uint32_t& outDim [[buffer(7)]], \
    device const int* slotIndices [[buffer(8)]], \
    threadgroup float* partials [[threadgroup(0)]], \
    uint row [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_threadgroup]], \
    uint laneCount [[threads_per_threadgroup]], \
    uint laneInSimd [[thread_index_in_simdgroup]], \
    uint simdIdx [[simdgroup_index_in_threadgroup]] \
) { \
    nemo_mxfp4_gemv_slots_t<S>( \
        weight, scale, input, output, weightOffset, scaleOffset, inDim, outDim, \
        slotIndices, partials, row, lane, laneCount, laneInSimd, simdIdx); \
}

#define NEMO_MXFP4_DOWN_SLOTS_KERNEL(NAME, S) \
kernel void NAME( \
    device const uchar* weight [[buffer(0)]], \
    device const uchar* scale [[buffer(1)]], \
    device const float* input [[buffer(2)]], \
    device float* output [[buffer(3)]], \
    constant uint64_t& weightOffset [[buffer(4)]], \
    constant uint64_t& scaleOffset [[buffer(5)]], \
    constant uint32_t& inDim [[buffer(6)]], \
    constant uint32_t& outDim [[buffer(7)]], \
    device const int* slotIndices [[buffer(8)]], \
    device const float* slotWeights [[buffer(9)]], \
    constant uint32_t& group [[buffer(10)]], \
    threadgroup float* partials [[threadgroup(0)]], \
    uint row [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_threadgroup]], \
    uint laneCount [[threads_per_threadgroup]], \
    uint laneInSimd [[thread_index_in_simdgroup]], \
    uint simdIdx [[simdgroup_index_in_threadgroup]] \
) { \
    nemo_mxfp4_down_accumulate_slots_t<S>( \
        weight, scale, input, output, weightOffset, scaleOffset, inDim, outDim, \
        slotIndices, slotWeights, group, partials, row, lane, laneCount, laneInSimd, simdIdx); \
}

NEMO_MXFP4_SLOTS_KERNEL(nemo_mxfp4_gemv_slots_1, 1)
NEMO_MXFP4_SLOTS_KERNEL(nemo_mxfp4_gemv_slots_2, 2)
NEMO_MXFP4_SLOTS_KERNEL(nemo_mxfp4_gemv_slots_3, 3)
NEMO_MXFP4_SLOTS_KERNEL(nemo_mxfp4_gemv_slots_4, 4)
NEMO_MXFP4_SLOTS_KERNEL(nemo_mxfp4_gemv_slots_5, 5)
NEMO_MXFP4_SLOTS_KERNEL(nemo_mxfp4_gemv_slots_6, 6)
NEMO_MXFP4_SLOTS_KERNEL(nemo_mxfp4_gemv_slots_7, 7)
NEMO_MXFP4_SLOTS_KERNEL(nemo_mxfp4_gemv_slots_8, 8)
NEMO_MXFP4_DOWN_SLOTS_KERNEL(nemo_mxfp4_down_accumulate_slots_1, 1)
NEMO_MXFP4_DOWN_SLOTS_KERNEL(nemo_mxfp4_down_accumulate_slots_2, 2)
NEMO_MXFP4_DOWN_SLOTS_KERNEL(nemo_mxfp4_down_accumulate_slots_3, 3)
NEMO_MXFP4_DOWN_SLOTS_KERNEL(nemo_mxfp4_down_accumulate_slots_4, 4)
NEMO_MXFP4_DOWN_SLOTS_KERNEL(nemo_mxfp4_down_accumulate_slots_5, 5)
NEMO_MXFP4_DOWN_SLOTS_KERNEL(nemo_mxfp4_down_accumulate_slots_6, 6)
NEMO_MXFP4_DOWN_SLOTS_KERNEL(nemo_mxfp4_down_accumulate_slots_7, 7)
NEMO_MXFP4_DOWN_SLOTS_KERNEL(nemo_mxfp4_down_accumulate_slots_8, 8)


/// The routed experts' grouped form: ONE dispatch per slot count S covers
/// every expert group of the block that has that S.
///
/// The per-group form dispatches w1 and w2 once per expert group -- 47 groups
/// for a block of eight positions, so 94 dispatches a MoE block and ~84,000
/// over a 256-position prefill. Measured on the repo's own metallib with a
/// fixed 64-expert total and only the experts-per-dispatch varied, the GPU
/// window is 0.678 ms at 1 expert per dispatch against 0.448 ms at 64: a
/// ~3.6 us fixed cost per launch (w1) and ~5.3 us (w2), against 0.63 us of
/// host encode time. The grid is the same 4,096 threadgroups either way, so
/// the cost is the launch, not the work.
///
/// The grid is (outDim * bucketCount, 1, 1): threadgroup `gid` owns row
/// `gid % outDim` of bucket `gid / outDim`, and reads that bucket's weight
/// and scale offsets, slot indices and ORIGINAL group id from device arrays
/// the host filled once per block. One dispatch per S rather than one for all
/// groups because S is the template parameter: a runtime `switch` on S puts
/// all eight accumulator arrays in the same frame and measured 0.73x of the
/// per-group form (the same register-pressure wall the runtime-`slotCount`
/// form hit).
///
/// RACE-FREE BY CONSTRUCTION. A position routes to 10 experts, so one slot
/// appears in 10 groups; the per-group form writes `expertPre[slot]` and
/// accumulates `routedAccum[slot]`, which is safe only because the dispatches
/// are serialized. A grouped dispatch runs every bucket concurrently, so both
/// the activation and the down projection are indexed by (group * 8 + slot)
/// instead -- each group owns its own row -- and a final reduction sums the
/// per-group partials into `routedAccum[slot]` in each slot's own
/// router-selection order (`slotGroupOrder`). The first version of this
/// kernel wrote the shared slot and differed on 4,608 of 6,144 accumulator
/// floats; the per-group row plus the selection-order reduce is what makes
/// it bit-identical (0 of 6,144) for every slot count.
///
/// The arithmetic is `nemo_mxfp4_gemv_slots_t`'s exactly.
///
/// `[[threadgroup(0)]]` needs S floats per 32 lanes.
// Race-free grouped w1+relu2: output row is (group * 8 + slot).
template <int S>
inline void nemo_mxfp4_gemv_groups_relu2_t(
    device const uchar* weight, device const uchar* scale,
    device const float* input, device float* output,
    uint64_t weightOffset, uint64_t scaleOffset,
    uint32_t inDim, uint32_t outDim,
    device const int* slotIndices,
    float clampScale,
    threadgroup float* partials,
    uint group, uint row, uint lane, uint laneCount, uint laneInSimd, uint simdIdx
) {
    if (row >= outDim || (inDim % 32u) != 0u) return;
    uint blocks = inDim / 32u;
    uint bytesPerRow = inDim / 2u;
    device const uchar* w = weight + weightOffset + (uint64_t)row * bytesPerRow;
    device const uchar* s = scale + scaleOffset + (uint64_t)row * blocks;
    float acc[S];
    int index[S];
    for (int i = 0; i < S; i++) { acc[i] = 0.0f; index[i] = slotIndices[i]; }
    for (uint b = lane; b < blocks; b += laneCount) {
        device const uchar* wb = w + b * 16u;
        uchar4 b0 = nemo_load_uchar4_unaligned(wb + 0);
        uchar4 b1 = nemo_load_uchar4_unaligned(wb + 4);
        uchar4 b2 = nemo_load_uchar4_unaligned(wb + 8);
        uchar4 b3 = nemo_load_uchar4_unaligned(wb + 12);
        uchar sc = s[b];
        uint32_t xb = b * 32u;
        for (int i = 0; i < S; i++) {
            acc[i] += nemo_mxfp4_block_dot_loaded(
                b0, b1, b2, b3, input + (uint64_t)index[i] * inDim + xb, sc);
        }
    }
    for (int i = 0; i < S; i++) {
        float warpTotal = simd_sum(acc[i]);
        if (laneInSimd == 0u) partials[simdIdx * S + i] = warpTotal;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        for (int i = 0; i < S; i++) {
            float sum = 0.0f;
            for (uint32_t g = 0; g < simdCount; ++g) sum += partials[g * S + i];
            float clamped = clampScale * tanh(sum / clampScale);
            float relu = max(0.0f, clamped);
            output[(uint64_t)(group * 8u + index[i]) * outDim + row] = nemo_round_bf16(relu * relu);
        }
    }
}

// Race-free grouped down: reads the per-group activation row, writes a
// per-group partial (group * 8 + slot) -- no shared accumulator.
template <int S>
inline void nemo_mxfp4_down_groups_t(
    device const uchar* weight, device const uchar* scale,
    device const float* input, device float* output,
    uint64_t weightOffset, uint64_t scaleOffset,
    uint32_t inDim, uint32_t outDim,
    device const int* slotIndices, device const float* slotWeights,
    threadgroup float* partials,
    uint group, uint row, uint lane, uint laneCount, uint laneInSimd, uint simdIdx
) {
    if (row >= outDim || (inDim % 32u) != 0u) return;
    uint blocks = inDim / 32u;
    uint bytesPerRow = inDim / 2u;
    device const uchar* w = weight + weightOffset + (uint64_t)row * bytesPerRow;
    device const uchar* s = scale + scaleOffset + (uint64_t)row * blocks;
    float acc[S];
    int index[S];
    float slotWeight[S];
    for (int i = 0; i < S; i++) {
        acc[i] = 0.0f; index[i] = slotIndices[i]; slotWeight[i] = slotWeights[i];
    }
    for (uint b = lane; b < blocks; b += laneCount) {
        device const uchar* wb = w + b * 16u;
        uchar4 b0 = nemo_load_uchar4_unaligned(wb + 0);
        uchar4 b1 = nemo_load_uchar4_unaligned(wb + 4);
        uchar4 b2 = nemo_load_uchar4_unaligned(wb + 8);
        uchar4 b3 = nemo_load_uchar4_unaligned(wb + 12);
        uchar sc = s[b];
        uint32_t xb = b * 32u;
        for (int i = 0; i < S; i++) {
            acc[i] += nemo_mxfp4_block_dot_loaded(
                b0, b1, b2, b3, input + (uint64_t)(group * 8u + index[i]) * inDim + xb, sc);
        }
    }
    for (int i = 0; i < S; i++) {
        float warpTotal = simd_sum(acc[i]);
        if (laneInSimd == 0u) partials[simdIdx * S + i] = warpTotal;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        for (int i = 0; i < S; i++) {
            float sum = 0.0f;
            for (uint32_t g = 0; g < simdCount; ++g) sum += partials[g * S + i];
            output[(uint64_t)(group * 8u + index[i]) * outDim + row] = slotWeight[i] * sum;
        }
    }
}

#define GROUPS_RELU2_KERNEL(NAME, S) \
kernel void NAME( \
    device const uchar* weight [[buffer(0)]], \
    device const uchar* scale [[buffer(1)]], \
    device const float* input [[buffer(2)]], \
    device float* output [[buffer(3)]], \
    device const uint64_t* groupWeightOffsets [[buffer(4)]], \
    device const uint64_t* groupScaleOffsets [[buffer(5)]], \
    device const int* groupSlotIndices [[buffer(6)]], \
    device const uint32_t* groupIds [[buffer(7)]], \
    constant uint32_t& inDim [[buffer(8)]], \
    constant uint32_t& outDim [[buffer(9)]], \
    constant float& clampScale [[buffer(10)]], \
    threadgroup float* partials [[threadgroup(0)]], \
    uint gid [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_threadgroup]], \
    uint laneCount [[threads_per_threadgroup]], \
    uint laneInSimd [[thread_index_in_simdgroup]], \
    uint simdIdx [[simdgroup_index_in_threadgroup]] \
) { \
    uint bucket = gid / outDim; \
    uint row = gid % outDim; \
    uint group = groupIds[bucket]; \
    nemo_mxfp4_gemv_groups_relu2_t<S>( \
        weight, scale, input, output, \
        groupWeightOffsets[bucket], groupScaleOffsets[bucket], \
        inDim, outDim, groupSlotIndices + bucket * 8u, clampScale, \
        partials, group, row, lane, laneCount, laneInSimd, simdIdx); \
}

#define DOWN_GROUPS_KERNEL(NAME, S) \
kernel void NAME( \
    device const uchar* weight [[buffer(0)]], \
    device const uchar* scale [[buffer(1)]], \
    device const float* input [[buffer(2)]], \
    device float* output [[buffer(3)]], \
    device const uint64_t* groupWeightOffsets [[buffer(4)]], \
    device const uint64_t* groupScaleOffsets [[buffer(5)]], \
    device const int* groupSlotIndices [[buffer(6)]], \
    device const float* groupSlotWeights [[buffer(7)]], \
    device const uint32_t* groupIds [[buffer(8)]], \
    constant uint32_t& inDim [[buffer(9)]], \
    constant uint32_t& outDim [[buffer(10)]], \
    threadgroup float* partials [[threadgroup(0)]], \
    uint gid [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_threadgroup]], \
    uint laneCount [[threads_per_threadgroup]], \
    uint laneInSimd [[thread_index_in_simdgroup]], \
    uint simdIdx [[simdgroup_index_in_threadgroup]] \
) { \
    uint bucket = gid / outDim; \
    uint row = gid % outDim; \
    uint group = groupIds[bucket]; \
    nemo_mxfp4_down_groups_t<S>( \
        weight, scale, input, output, \
        groupWeightOffsets[bucket], groupScaleOffsets[bucket], \
        inDim, outDim, groupSlotIndices + bucket * 8u, \
        groupSlotWeights + bucket * 8u, \
        partials, group, row, lane, laneCount, laneInSimd, simdIdx); \
}

GROUPS_RELU2_KERNEL(nemo_mxfp4_gemv_groups_relu2_1, 1)
GROUPS_RELU2_KERNEL(nemo_mxfp4_gemv_groups_relu2_2, 2)
GROUPS_RELU2_KERNEL(nemo_mxfp4_gemv_groups_relu2_3, 3)
GROUPS_RELU2_KERNEL(nemo_mxfp4_gemv_groups_relu2_4, 4)
GROUPS_RELU2_KERNEL(nemo_mxfp4_gemv_groups_relu2_5, 5)
GROUPS_RELU2_KERNEL(nemo_mxfp4_gemv_groups_relu2_6, 6)
GROUPS_RELU2_KERNEL(nemo_mxfp4_gemv_groups_relu2_7, 7)
GROUPS_RELU2_KERNEL(nemo_mxfp4_gemv_groups_relu2_8, 8)
DOWN_GROUPS_KERNEL(nemo_mxfp4_down_groups_1, 1)
DOWN_GROUPS_KERNEL(nemo_mxfp4_down_groups_2, 2)
DOWN_GROUPS_KERNEL(nemo_mxfp4_down_groups_3, 3)
DOWN_GROUPS_KERNEL(nemo_mxfp4_down_groups_4, 4)
DOWN_GROUPS_KERNEL(nemo_mxfp4_down_groups_5, 5)
DOWN_GROUPS_KERNEL(nemo_mxfp4_down_groups_6, 6)
DOWN_GROUPS_KERNEL(nemo_mxfp4_down_groups_7, 7)
DOWN_GROUPS_KERNEL(nemo_mxfp4_down_groups_8, 8)

// Reduction into the slot's accumulator in the slot's OWN router-selection
// order: `slotGroupOrder[slot * expertsPerSlot + k]` is the group index of
// the slot's k-th selected expert. The partial rows are summed in that order
// rather than in group-id (first-appearance) order, so the result is
// bit-identical to the per-position kernel's sequential accumulation for
// every slot count, not only a one-position block.
kernel void nemo_mxfp4_group_reduce(
    device const float* partials [[buffer(0)]],
    device float* output [[buffer(1)]],
    device const int* slotGroupOrder [[buffer(2)]],
    constant uint32_t& groupCount [[buffer(3)]],
    constant uint32_t& slotCount [[buffer(4)]],
    constant uint32_t& width [[buffer(5)]],
    constant uint32_t& expertsPerSlot [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= slotCount * width) return;
    uint slot = gid / width;
    uint d = gid % width;
    float sum = 0.0f;
    for (uint k = 0; k < expertsPerSlot; k++) {
        int g = slotGroupOrder[slot * expertsPerSlot + k];
        if (g < 0 || (uint)g >= groupCount) continue;
        sum += partials[(uint64_t)((uint)g * 8u + slot) * width + d];
    }
    output[gid] = sum;
}

/// MXFP4 down projection accumulate, one threadgroup per output row:
/// `y[row] += routingWeight * dot(W[row], x)`.
///
/// The same reshape as `nemo_mxfp4_gemv_rows`, and the shape that needed it
/// most: w2 is 768 rows of 4,096 columns, so the one-thread form was 768
/// threads -- three threadgroups -- each walking 128 blocks, and measured
/// 17 GB/s.
kernel void nemo_mxfp4_down_accumulate_rows(
    device const uchar* weight [[buffer(0)]],
    device const uchar* scale [[buffer(1)]],
    device const float* input [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint64_t& weightOffset [[buffer(4)]],
    constant uint64_t& scaleOffset [[buffer(5)]],
    constant uint32_t& inDim [[buffer(6)]],
    constant uint32_t& outDim [[buffer(7)]],
    constant float& routingWeight [[buffer(8)]],
    threadgroup float* partials [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (row >= outDim || (inDim % 32u) != 0u) return;
    uint blocks = inDim / 32u;
    uint bytesPerRow = inDim / 2u;
    device const uchar* w = weight + weightOffset + (uint64_t)row * bytesPerRow;
    device const uchar* s = scale + scaleOffset + (uint64_t)row * blocks;
    float total = 0.0f;
    for (uint b = lane; b < blocks; b += laneCount) {
        total += nemo_mxfp4_block_dot(w + b * 16u, input + b * 32u, s[b]);
    }
    float warpTotal = simd_sum(total);
    if (laneInSimd == 0u) partials[simdIdx] = warpTotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        float sum = 0.0f;
        for (uint32_t g = 0; g < simdCount; ++g) sum += partials[g];
        output[row] += routingWeight * sum;
    }
}

/// The BF16 GEMV over a block of up to eight positions, weight-stationary.
///
/// `bf16_gemv_rows` gives a threadgroup one (row, position) pair, so a block of
/// eight positions reads the same weight row eight times: a 3,072-wide
/// projection is 18.9 MB and a 1,000-token prompt reads it 1,000 times. Here a
/// threadgroup owns one output row and streams it ONCE, keeping one
/// accumulator PAIR per position, so the weight is read exactly as often as it
/// changes.
///
/// The accumulation order is `bf16_gemv_rows`'s exactly -- the same lane
/// assignment (`i = lane, lane + laneCount, ...`), the same two-accumulator
/// pairing per position (`a*` takes the low half of each `ushort4`, `b*` the
/// high half), the same `simd_sum(a + b)` and the same lane-0 pass over the
/// SIMD partials -- so a block of eight produces the same bits the
/// per-position kernel produces for each of its eight positions. That is what
/// makes the block path a scheduling change rather than a numeric one: the
/// parity gate compares the two paths at zero, not at a tolerance.
///
/// It only holds because the file turns FMA contraction off
/// (`#pragma clang fp contract(off)` at the top): the compiler contracts the
/// eight-position loop's multiply-adds and not the one-position loop's, which
/// made slots 1..7 differ by 1 ULP. A pragma scoped to this kernel made it
/// worse, because both sides must contract or neither.
///
/// The tail columns (`inDim % 4`) go to `a*` only, as they do in
/// `bf16_gemv_rows`. No published row of this model needs it (2,304 and 3,072
/// are both multiples of four), but dropping them would be a wrong number
/// rather than an error.
///
/// Grid: (outDim, 1, 1), one threadgroup per output row. `[[threadgroup(0)]]`
/// needs eight floats per 32 lanes, laid out warp-major.
kernel void nemo_bf16_gemv_rows8(
    device const ushort* rawWeightBuffer [[buffer(0)]],
    device const float* inputVector [[buffer(1)]],
    device float* outputVector [[buffer(2)]],
    constant uint64_t& weightOffset [[buffer(3)]],
    constant uint32_t& inDim [[buffer(4)]],
    constant uint32_t& outDim [[buffer(5)]],
    constant uint32_t& inputRowStride [[buffer(6)]],
    constant uint32_t& outputRowStride [[buffer(7)]],
    constant uint32_t& slots [[buffer(8)]],
    threadgroup float* partials [[threadgroup(0)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (inDim == 0u || outDim == 0u || row >= outDim) return;

    uint32_t inStride = inputRowStride != 0u ? inputRowStride : inDim;
    uint32_t outStride = outputRowStride != 0u ? outputRowStride : outDim;
    device const ushort* wRow = rawWeightBuffer + (weightOffset / 2) + ((uint64_t)row * inDim);

    // One accumulator pair per position, named rather than indexed: an array
    // indexed by a runtime bound does not stay in registers.
    float a0 = 0.0f, b0 = 0.0f;
    float a1 = 0.0f, b1 = 0.0f;
    float a2 = 0.0f, b2 = 0.0f;
    float a3 = 0.0f, b3 = 0.0f;
    float a4 = 0.0f, b4 = 0.0f;
    float a5 = 0.0f, b5 = 0.0f;
    float a6 = 0.0f, b6 = 0.0f;
    float a7 = 0.0f, b7 = 0.0f;
    uint32_t num4 = inDim / 4;
    for (uint32_t i = lane; i < num4; i += laneCount) {
        uint32_t base = i * 4;
        ushort4 w4 = load_ushort4_unaligned(wRow + base);
        device const float* p = inputVector + base;
        float4 v0 = *(device const float4*)(p);
        a0 += (bf16_to_fp32(w4.x) * v0.x) + (bf16_to_fp32(w4.y) * v0.y);
        b0 += (bf16_to_fp32(w4.z) * v0.z) + (bf16_to_fp32(w4.w) * v0.w);
        // Rows 1..7 are loaded ONLY when the block really has them: the output
        // write was guarded by `slots`, the LOADS were not, so a block of fewer
        // than eight positions read past the end of the input buffer (or read
        // the next buffer's bytes) and folded them into accumulators that were
        // then discarded -- an out-of-bounds read with no error anywhere.
        if (1u < slots) {
            float4 v1 = *(device const float4*)(p + inStride);
            a1 += (bf16_to_fp32(w4.x) * v1.x) + (bf16_to_fp32(w4.y) * v1.y);
            b1 += (bf16_to_fp32(w4.z) * v1.z) + (bf16_to_fp32(w4.w) * v1.w);
        }
        if (2u < slots) {
            float4 v2 = *(device const float4*)(p + 2 * inStride);
            a2 += (bf16_to_fp32(w4.x) * v2.x) + (bf16_to_fp32(w4.y) * v2.y);
            b2 += (bf16_to_fp32(w4.z) * v2.z) + (bf16_to_fp32(w4.w) * v2.w);
        }
        if (3u < slots) {
            float4 v3 = *(device const float4*)(p + 3 * inStride);
            a3 += (bf16_to_fp32(w4.x) * v3.x) + (bf16_to_fp32(w4.y) * v3.y);
            b3 += (bf16_to_fp32(w4.z) * v3.z) + (bf16_to_fp32(w4.w) * v3.w);
        }
        if (4u < slots) {
            float4 v4 = *(device const float4*)(p + 4 * inStride);
            a4 += (bf16_to_fp32(w4.x) * v4.x) + (bf16_to_fp32(w4.y) * v4.y);
            b4 += (bf16_to_fp32(w4.z) * v4.z) + (bf16_to_fp32(w4.w) * v4.w);
        }
        if (5u < slots) {
            float4 v5 = *(device const float4*)(p + 5 * inStride);
            a5 += (bf16_to_fp32(w4.x) * v5.x) + (bf16_to_fp32(w4.y) * v5.y);
            b5 += (bf16_to_fp32(w4.z) * v5.z) + (bf16_to_fp32(w4.w) * v5.w);
        }
        if (6u < slots) {
            float4 v6 = *(device const float4*)(p + 6 * inStride);
            a6 += (bf16_to_fp32(w4.x) * v6.x) + (bf16_to_fp32(w4.y) * v6.y);
            b6 += (bf16_to_fp32(w4.z) * v6.z) + (bf16_to_fp32(w4.w) * v6.w);
        }
        if (7u < slots) {
            float4 v7 = *(device const float4*)(p + 7 * inStride);
            a7 += (bf16_to_fp32(w4.x) * v7.x) + (bf16_to_fp32(w4.y) * v7.y);
            b7 += (bf16_to_fp32(w4.z) * v7.z) + (bf16_to_fp32(w4.w) * v7.w);
        }
    }
    for (uint32_t i = num4 * 4 + lane; i < inDim; i += laneCount) {
        float w = bf16_to_fp32(wRow[i]);
        a0 += w * inputVector[i];
        if (1u < slots) a1 += w * inputVector[inStride + i];
        if (2u < slots) a2 += w * inputVector[2 * inStride + i];
        if (3u < slots) a3 += w * inputVector[3 * inStride + i];
        if (4u < slots) a4 += w * inputVector[4 * inStride + i];
        if (5u < slots) a5 += w * inputVector[5 * inStride + i];
        if (6u < slots) a6 += w * inputVector[6 * inStride + i];
        if (7u < slots) a7 += w * inputVector[7 * inStride + i];
    }

    float s0 = simd_sum(a0 + b0);
    float s1 = simd_sum(a1 + b1);
    float s2 = simd_sum(a2 + b2);
    float s3 = simd_sum(a3 + b3);
    float s4 = simd_sum(a4 + b4);
    float s5 = simd_sum(a5 + b5);
    float s6 = simd_sum(a6 + b6);
    float s7 = simd_sum(a7 + b7);
    if (laneInSimd == 0u) {
        uint32_t base = simdIdx * 8u;
        partials[base + 0u] = s0;
        partials[base + 1u] = s1;
        partials[base + 2u] = s2;
        partials[base + 3u] = s3;
        partials[base + 4u] = s4;
        partials[base + 5u] = s5;
        partials[base + 6u] = s6;
        partials[base + 7u] = s7;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        float t4 = 0.0f, t5 = 0.0f, t6 = 0.0f, t7 = 0.0f;
        for (uint32_t g = 0; g < simdCount; ++g) {
            uint32_t base = g * 8u;
            t0 += partials[base + 0u];
            t1 += partials[base + 1u];
            t2 += partials[base + 2u];
            t3 += partials[base + 3u];
            t4 += partials[base + 4u];
            t5 += partials[base + 5u];
            t6 += partials[base + 6u];
            t7 += partials[base + 7u];
        }
        if (0u < slots) outputVector[0u * outStride + row] = t0;
        if (1u < slots) outputVector[1u * outStride + row] = t1;
        if (2u < slots) outputVector[2u * outStride + row] = t2;
        if (3u < slots) outputVector[3u * outStride + row] = t3;
        if (4u < slots) outputVector[4u * outStride + row] = t4;
        if (5u < slots) outputVector[5u * outStride + row] = t5;
        if (6u < slots) outputVector[6u * outStride + row] = t6;
        if (7u < slots) outputVector[7u * outStride + row] = t7;
    }
}

/// The BF16 GEMV over a block of up to eight positions, TWO output rows per
/// threadgroup.
///
/// `nemo_bf16_gemv_rows8` gives a threadgroup one output row and loads the
/// block's eight input vectors once per four weight elements -- eight `float4`
/// loads per `ushort4` of weight, so the input traffic is sixteen times the
/// weight traffic and the kernel measured 290 GB/s where a weight-only control
/// reaches ~600 GB/s. Here a threadgroup owns TWO consecutive rows and hoists
/// the eight input loads above both rows' multiply-adds, halving the input
/// loads. Each row's accumulation order is exactly `nemo_bf16_gemv_rows8`'s
/// (same lane assignment, same `a`/`b` pairing, same `simd_sum`), so the
/// output is bit-identical (0 of 8*3072 differ on the check).
///
/// Grid: (ceil(outDim / 2), 1, 1), one threadgroup per row pair; a trailing
/// odd row is handled by the `row1 < outDim` guard. `[[threadgroup(0)]]` needs
/// eight floats per 32 lanes per row (sixteen for the pair).
kernel void nemo_bf16_gemv_rows8_x2(
    device const ushort* rawWeightBuffer [[buffer(0)]],
    device const float* inputVector [[buffer(1)]],
    device float* outputVector [[buffer(2)]],
    constant uint64_t& weightOffset [[buffer(3)]],
    constant uint32_t& inDim [[buffer(4)]],
    constant uint32_t& outDim [[buffer(5)]],
    constant uint32_t& inputRowStride [[buffer(6)]],
    constant uint32_t& outputRowStride [[buffer(7)]],
    constant uint32_t& slots [[buffer(8)]],
    threadgroup float* partials [[threadgroup(0)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]],
    uint laneCount [[threads_per_threadgroup]],
    uint laneInSimd [[thread_index_in_simdgroup]],
    uint simdIdx [[simdgroup_index_in_threadgroup]]
) {
    if (inDim == 0u || outDim == 0u) return;
    uint firstRow = group * 2u;
    if (firstRow >= outDim) return;
    // The trailing row of an odd `outDim` has no second row: reading
    // `wBase + 1 * inDim` there is one row past the weight buffer.
    bool hasRow1 = (firstRow + 1u) < outDim;
    uint32_t inStride = inputRowStride != 0u ? inputRowStride : inDim;
    uint32_t outStride = outputRowStride != 0u ? outputRowStride : outDim;
    device const ushort* wBase = rawWeightBuffer + (weightOffset / 2) + ((uint64_t)firstRow * inDim);
    float a0_0 = 0.0f, b0_0 = 0.0f;
    float a0_1 = 0.0f, b0_1 = 0.0f;
    float a0_2 = 0.0f, b0_2 = 0.0f;
    float a0_3 = 0.0f, b0_3 = 0.0f;
    float a0_4 = 0.0f, b0_4 = 0.0f;
    float a0_5 = 0.0f, b0_5 = 0.0f;
    float a0_6 = 0.0f, b0_6 = 0.0f;
    float a0_7 = 0.0f, b0_7 = 0.0f;
    float a1_0 = 0.0f, b1_0 = 0.0f;
    float a1_1 = 0.0f, b1_1 = 0.0f;
    float a1_2 = 0.0f, b1_2 = 0.0f;
    float a1_3 = 0.0f, b1_3 = 0.0f;
    float a1_4 = 0.0f, b1_4 = 0.0f;
    float a1_5 = 0.0f, b1_5 = 0.0f;
    float a1_6 = 0.0f, b1_6 = 0.0f;
    float a1_7 = 0.0f, b1_7 = 0.0f;
    uint32_t num4 = inDim / 4;
    for (uint32_t i = lane; i < num4; i += laneCount) {
        uint32_t base = i * 4;
        device const float* p = inputVector + base;
        // Rows 1..7 are loaded ONLY when the block really has them: the output
        // write was guarded by `slots`, the LOADS were not, so a block of fewer
        // than eight positions read past the end of the input buffer.
        float4 v0 = *(device const float4*)(p + 0);
        float4 v1 = (1u < slots) ? *(device const float4*)(p + 1 * inStride + 0) : float4(0.0f);
        float4 v2 = (2u < slots) ? *(device const float4*)(p + 2 * inStride + 0) : float4(0.0f);
        float4 v3 = (3u < slots) ? *(device const float4*)(p + 3 * inStride + 0) : float4(0.0f);
        float4 v4 = (4u < slots) ? *(device const float4*)(p + 4 * inStride + 0) : float4(0.0f);
        float4 v5 = (5u < slots) ? *(device const float4*)(p + 5 * inStride + 0) : float4(0.0f);
        float4 v6 = (6u < slots) ? *(device const float4*)(p + 6 * inStride + 0) : float4(0.0f);
        float4 v7 = (7u < slots) ? *(device const float4*)(p + 7 * inStride + 0) : float4(0.0f);
        ushort4 w4_0 = load_ushort4_unaligned(wBase + (uint64_t)0u * inDim + base);
        float w0_0 = bf16_to_fp32(w4_0.x), w0_1 = bf16_to_fp32(w4_0.y);
        float w0_2 = bf16_to_fp32(w4_0.z), w0_3 = bf16_to_fp32(w4_0.w);
        a0_0 += (w0_0 * v0.x) + (w0_1 * v0.y);
        b0_0 += (w0_2 * v0.z) + (w0_3 * v0.w);
        a0_1 += (w0_0 * v1.x) + (w0_1 * v1.y);
        b0_1 += (w0_2 * v1.z) + (w0_3 * v1.w);
        a0_2 += (w0_0 * v2.x) + (w0_1 * v2.y);
        b0_2 += (w0_2 * v2.z) + (w0_3 * v2.w);
        a0_3 += (w0_0 * v3.x) + (w0_1 * v3.y);
        b0_3 += (w0_2 * v3.z) + (w0_3 * v3.w);
        a0_4 += (w0_0 * v4.x) + (w0_1 * v4.y);
        b0_4 += (w0_2 * v4.z) + (w0_3 * v4.w);
        a0_5 += (w0_0 * v5.x) + (w0_1 * v5.y);
        b0_5 += (w0_2 * v5.z) + (w0_3 * v5.w);
        a0_6 += (w0_0 * v6.x) + (w0_1 * v6.y);
        b0_6 += (w0_2 * v6.z) + (w0_3 * v6.w);
        a0_7 += (w0_0 * v7.x) + (w0_1 * v7.y);
        b0_7 += (w0_2 * v7.z) + (w0_3 * v7.w);
        ushort4 w4_1 = hasRow1
            ? load_ushort4_unaligned(wBase + (uint64_t)1u * inDim + base)
            : ushort4(0);
        float w1_0 = bf16_to_fp32(w4_1.x), w1_1 = bf16_to_fp32(w4_1.y);
        float w1_2 = bf16_to_fp32(w4_1.z), w1_3 = bf16_to_fp32(w4_1.w);
        a1_0 += (w1_0 * v0.x) + (w1_1 * v0.y);
        b1_0 += (w1_2 * v0.z) + (w1_3 * v0.w);
        a1_1 += (w1_0 * v1.x) + (w1_1 * v1.y);
        b1_1 += (w1_2 * v1.z) + (w1_3 * v1.w);
        a1_2 += (w1_0 * v2.x) + (w1_1 * v2.y);
        b1_2 += (w1_2 * v2.z) + (w1_3 * v2.w);
        a1_3 += (w1_0 * v3.x) + (w1_1 * v3.y);
        b1_3 += (w1_2 * v3.z) + (w1_3 * v3.w);
        a1_4 += (w1_0 * v4.x) + (w1_1 * v4.y);
        b1_4 += (w1_2 * v4.z) + (w1_3 * v4.w);
        a1_5 += (w1_0 * v5.x) + (w1_1 * v5.y);
        b1_5 += (w1_2 * v5.z) + (w1_3 * v5.w);
        a1_6 += (w1_0 * v6.x) + (w1_1 * v6.y);
        b1_6 += (w1_2 * v6.z) + (w1_3 * v6.w);
        a1_7 += (w1_0 * v7.x) + (w1_1 * v7.y);
        b1_7 += (w1_2 * v7.z) + (w1_3 * v7.w);
    }
    for (uint32_t i = num4 * 4 + lane; i < inDim; i += laneCount) {
        float v0 = inputVector[i];
        float v1 = (1u < slots) ? inputVector[1 * inStride + i] : 0.0f;
        float v2 = (2u < slots) ? inputVector[2 * inStride + i] : 0.0f;
        float v3 = (3u < slots) ? inputVector[3 * inStride + i] : 0.0f;
        float v4 = (4u < slots) ? inputVector[4 * inStride + i] : 0.0f;
        float v5 = (5u < slots) ? inputVector[5 * inStride + i] : 0.0f;
        float v6 = (6u < slots) ? inputVector[6 * inStride + i] : 0.0f;
        float v7 = (7u < slots) ? inputVector[7 * inStride + i] : 0.0f;
        float w0 = bf16_to_fp32(wBase[(uint64_t)0u * inDim + i]);
        a0_0 += w0 * v0;
        a0_1 += w0 * v1;
        a0_2 += w0 * v2;
        a0_3 += w0 * v3;
        a0_4 += w0 * v4;
        a0_5 += w0 * v5;
        a0_6 += w0 * v6;
        a0_7 += w0 * v7;
        if (hasRow1) {
            float w1 = bf16_to_fp32(wBase[(uint64_t)1u * inDim + i]);
            a1_0 += w1 * v0;
            a1_1 += w1 * v1;
            a1_2 += w1 * v2;
            a1_3 += w1 * v3;
            a1_4 += w1 * v4;
            a1_5 += w1 * v5;
            a1_6 += w1 * v6;
            a1_7 += w1 * v7;
        }
    }
    float s0_0 = simd_sum(a0_0 + b0_0);
    float s0_1 = simd_sum(a0_1 + b0_1);
    float s0_2 = simd_sum(a0_2 + b0_2);
    float s0_3 = simd_sum(a0_3 + b0_3);
    float s0_4 = simd_sum(a0_4 + b0_4);
    float s0_5 = simd_sum(a0_5 + b0_5);
    float s0_6 = simd_sum(a0_6 + b0_6);
    float s0_7 = simd_sum(a0_7 + b0_7);
    float s1_0 = simd_sum(a1_0 + b1_0);
    float s1_1 = simd_sum(a1_1 + b1_1);
    float s1_2 = simd_sum(a1_2 + b1_2);
    float s1_3 = simd_sum(a1_3 + b1_3);
    float s1_4 = simd_sum(a1_4 + b1_4);
    float s1_5 = simd_sum(a1_5 + b1_5);
    float s1_6 = simd_sum(a1_6 + b1_6);
    float s1_7 = simd_sum(a1_7 + b1_7);
    if (laneInSimd == 0u) {
        uint32_t base = simdIdx * 16u;
        partials[base + 0u] = s0_0;
        partials[base + 1u] = s0_1;
        partials[base + 2u] = s0_2;
        partials[base + 3u] = s0_3;
        partials[base + 4u] = s0_4;
        partials[base + 5u] = s0_5;
        partials[base + 6u] = s0_6;
        partials[base + 7u] = s0_7;
        partials[base + 8u] = s1_0;
        partials[base + 9u] = s1_1;
        partials[base + 10u] = s1_2;
        partials[base + 11u] = s1_3;
        partials[base + 12u] = s1_4;
        partials[base + 13u] = s1_5;
        partials[base + 14u] = s1_6;
        partials[base + 15u] = s1_7;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint32_t simdCount = (laneCount + 31u) / 32u;
        float t0_0 = 0.0f;
        float t0_1 = 0.0f;
        float t0_2 = 0.0f;
        float t0_3 = 0.0f;
        float t0_4 = 0.0f;
        float t0_5 = 0.0f;
        float t0_6 = 0.0f;
        float t0_7 = 0.0f;
        float t1_0 = 0.0f;
        float t1_1 = 0.0f;
        float t1_2 = 0.0f;
        float t1_3 = 0.0f;
        float t1_4 = 0.0f;
        float t1_5 = 0.0f;
        float t1_6 = 0.0f;
        float t1_7 = 0.0f;
        for (uint32_t g = 0; g < simdCount; ++g) {
            uint32_t base = g * 16u;
            t0_0 += partials[base + 0u];
            t0_1 += partials[base + 1u];
            t0_2 += partials[base + 2u];
            t0_3 += partials[base + 3u];
            t0_4 += partials[base + 4u];
            t0_5 += partials[base + 5u];
            t0_6 += partials[base + 6u];
            t0_7 += partials[base + 7u];
            t1_0 += partials[base + 8u];
            t1_1 += partials[base + 9u];
            t1_2 += partials[base + 10u];
            t1_3 += partials[base + 11u];
            t1_4 += partials[base + 12u];
            t1_5 += partials[base + 13u];
            t1_6 += partials[base + 14u];
            t1_7 += partials[base + 15u];
        }
        uint row0 = firstRow + 0u;
        if (row0 < outDim) {
            if (0u < slots) outputVector[0u * outStride + row0] = t0_0;
            if (1u < slots) outputVector[1u * outStride + row0] = t0_1;
            if (2u < slots) outputVector[2u * outStride + row0] = t0_2;
            if (3u < slots) outputVector[3u * outStride + row0] = t0_3;
            if (4u < slots) outputVector[4u * outStride + row0] = t0_4;
            if (5u < slots) outputVector[5u * outStride + row0] = t0_5;
            if (6u < slots) outputVector[6u * outStride + row0] = t0_6;
            if (7u < slots) outputVector[7u * outStride + row0] = t0_7;
        }
        uint row1 = firstRow + 1u;
        if (row1 < outDim) {
            if (0u < slots) outputVector[0u * outStride + row1] = t1_0;
            if (1u < slots) outputVector[1u * outStride + row1] = t1_1;
            if (2u < slots) outputVector[2u * outStride + row1] = t1_2;
            if (3u < slots) outputVector[3u * outStride + row1] = t1_3;
            if (4u < slots) outputVector[4u * outStride + row1] = t1_4;
            if (5u < slots) outputVector[5u * outStride + row1] = t1_5;
            if (6u < slots) outputVector[6u * outStride + row1] = t1_6;
            if (7u < slots) outputVector[7u * outStride + row1] = t1_7;
        }
    }
}

/// `y[i] += x[i]` (the shared expert's contribution folded into the routed
/// output).
kernel void nemo_vector_add(
    device float* destination [[buffer(0)]],
    device const float* source [[buffer(1)]],
    constant uint32_t& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    destination[gid] += source[gid];
}

/// `slots` vectors of `count` floats added in ONE dispatch: vector `slot` is
/// `destination + slot * stride` and `source + slot * stride`.
///
/// The MoE block folds the shared expert into the routed output once per
/// position -- 7,168 dispatches over a 256-position prefill. The vectors are
/// independent and both buffers are slot-major, so the slot is the high part
/// of the flat index. A decode position is `slots = 1`.
kernel void nemo_vector_add_slots(
    device float* destination [[buffer(0)]],
    device const float* source [[buffer(1)]],
    constant uint32_t& count [[buffer(2)]],
    constant uint32_t& stride [[buffer(3)]],
    constant uint32_t& slots [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint slot = gid / count;
    if (slot >= slots) return;
    uint i = gid % count;
    uint64_t base = (uint64_t)slot * stride + i;
    destination[base] += source[base];
}

/// `y[i] = 0` for `count` floats.
kernel void nemo_clear(
    device float* values [[buffer(0)]],
    constant uint32_t& count [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    values[gid] = 0.0f;
}

/// `slots` vectors of `count` floats zeroed in ONE dispatch.
///
/// The MoE block zeroes the routed accumulator once per position -- 7,168
/// dispatches over a 256-position prefill, each one a single tiny dispatch.
/// The vectors are independent and the buffer is slot-major, so the slot is
/// the high part of the flat index. A decode position is `slots = 1`.
kernel void nemo_clear_slots(
    device float* values [[buffer(0)]],
    constant uint32_t& count [[buffer(1)]],
    constant uint32_t& stride [[buffer(2)]],
    constant uint32_t& slots [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint slot = gid / count;
    if (slot >= slots) return;
    uint i = gid % count;
    values[(uint64_t)slot * stride + i] = 0.0f;
}
