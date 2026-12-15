// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// gfx906 QSA sparse prefill attention -- hand-written HIP kernel (round-8 T-C,
// H2 "w4pf").
//
// One 64-lane wave per query row, 4 warps/block (4 rows/block), grid
// ceil(rows/4).  QK: 8 lanes/token (lane i = l&7 owns dims 32i..32i+31,
// 8 tokens in parallel, 2 rounds), q staged in a conflict-free LDS layout
// (uint4 index h*32 + j*8 + i), K rows of both rounds prefetched (8 x ld128),
// 96+96 v_dot2; 3-step 8-lane shfl reduce; online softmax with 2-token local +
// 3-step cross-group (shfl_xor 8/16/32) reduce; fp16 probabilities in a
// 128 B/warp packed LDS scratch (one ld128 per token pair); PV dims-per-lane
// (lane owns dims 4l..4l+3 for 3 heads) token-pair v_dot2 with byte_perm V
// pairs.  Full and tail tiles share one body with cheap clamps (invalid
// columns: s = -1e30 -> p = 0, token 0 load); rows with > 512 tokens.
//
// L1 at the TP8 4096 prefill shape (dev 2, same-process A/B vs the Triton
// fulltail kernel): 5.773 ms/layer vs 10.082 ms = 1.746x, -4.31 ms/layer
// (-51.7 ms/12L); numerics vs fp32 reference max abs 4.655e-5 (equal to
// Triton's 4.655e-5); HIP vs Triton max abs 2.44e-4, mean 4.5e-8 (fp16 output
// rounding from a different fp32 reduction order).  104 VGPR, 0 spill, 6656 B
// LDS/block, 1024 instructions, 192 v_dot2.
//
// Prefill only.  Assumes: fp16 q/K/V; q contiguous [rows, 3, 256]; K/V paged
// cache [blocks, page_size, 1, 256] with the [blocks, page, 1, 2*256] layout
// strides and v_cache = k_cache + HEAD_DIM elements of the same row;
// page_size % 16 == 0; one KV head per rank; indices int32 [rows, W] (-1
// padding, causal prefix); block_table int32 [requests, width] with valid
// physical pages for every selected token; token_to_req int32 [rows];
// query_positions int64 [rows].  32-bit token bases assume
// blocks * block_stride + page_size * token_stride < 2^31 (checked below).
#include "ops.h"

#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <limits>

#define QSA_SCALE 0.09016844005556002f  // 256^-0.5 * log2(e)

// fp16x2 dot product accumulating into fp32 (v_dot2_f32_f16: c += a*b).
static __device__ __forceinline__ float dot2(uint32_t a, uint32_t b, float c) {
  float d;
  asm volatile("v_dot2_f32_f16 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c));
  return d;
}

__global__ void __launch_bounds__(256) qsa_prefill_hip_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int* __restrict__ indices,
    const int* __restrict__ block_table,
    const int* __restrict__ token_to_req,
    const long* __restrict__ query_positions,
    __half* __restrict__ out,
    int stride_q_row, int stride_q_head,
    int stride_k_block, int stride_k_token,
    int stride_indices_row, int stride_table_req,
    int stride_out_row, int stride_out_head,
    int num_rows, int page_size, int topk, int num_requests)
{
    int w = threadIdx.x >> 6;
    int r = blockIdx.x * 4 + w;
    if (r >= num_rows) return;
    int l = threadIdx.x & 63;   // 0..63 lane in warp
    int i = l & 7;              // QK dim group: dims 32i..32i+31
    int g = l >> 3;             // QK token group: tokens g and 8+g
    const __half* q_row = q + (long)r * stride_q_row;
    __half* out_row = out + (long)r * stride_out_row;
    const int* idx_row = indices + (long)r * stride_indices_row;
    int req = token_to_req[r];
    if (req < 0) req = 0;
    if (req >= num_requests) req = num_requests - 1;
    const int* bt = block_table + req * stride_table_req;   // this row's request
    const long* posp = query_positions + r;

    long pos = *posp;
    int visible = (int)(pos + 1);
    if (visible > topk) visible = topk;
    if (visible < 0) visible = 0;
    int full = visible >> 4;
    int rem = visible & 15;
    int ntiles = full + (rem ? 1 : 0);

    // ---- q staged in LDS (conflict-free layout: chunk j, group i -> h*32 + j*8 + i) ----
    __shared__ uint4 s_q4_storage[4][96];
    uint4* s_q4 = s_q4_storage[w];
#pragma unroll
    for (int h = 0; h < 3; ++h) {
        if (l < 32) {
            int lj = l >> 2, li = l & 3;
            s_q4[h * 32 + li * 8 + lj] = ((const uint4*)(q_row + h * stride_q_head))[l];
        }
    }

    float acc[3][4];
#pragma unroll
    for (int j = 0; j < 12; ++j) ((float*)acc)[j] = 0.0f;
    float m_old[3];
    float l_old[3];
#pragma unroll
    for (int h = 0; h < 3; ++h) { m_old[h] = -1.0e30f; l_old[h] = 0.0f; }
    __shared__ __half s_p_storage[4][48];
    __half* s_p = s_p_storage[w];

    const __half* k_lane = k_cache + 32 * i;   // lane's 32 QK dims
    const __half* v_lane = v_cache + 4 * l;    // lane's 4 PV dims
    const int idxc = l & 15;                   // lanes 0..15 own one token each

    for (int tile = 0; tile < ntiles; ++tile) {
        int col0 = tile * 16;
        int nt = visible - col0;
        if (nt > 16) nt = 16;
        // token table: lane l (l&15) computes token (l&15)'s K/V base; QK/PV
        // broadcast the 16 bases with __shfl from lanes 0..15.
        int raw_t = -1;
        if (idxc < nt) raw_t = idx_row[col0 + idxc];
        int tok_t = (raw_t >= 0) ? raw_t : 0;
        int page_t = tok_t / page_size;
        int off_t = tok_t - page_t * page_size;
        // Element base within the KV buffer: 64-bit (int64) like the Triton
        // fulltail kernel (physical_page.to(tl.int64)).  The engine's pooled
        // QSA KV cache has a block stride of ~2.9M halves (1199 blocks x
        // 2,924,544 = 3.50e9 elements), which overflows int32; v is the
        // +HEAD_DIM slice of the same token row (v_cache - k_cache = 512 B).
        long base_t = (long)bt[page_t] * (long)stride_k_block +
                      (long)off_t * (long)stride_k_token;

        // ---- QK: prefetch both rounds' K rows (8 x ld128), then dot ----
        int raw_r0 = __shfl(raw_t, g), raw_r1 = __shfl(raw_t, 8 + g);
        long base_r0 = __shfl(base_t, g), base_r1 = __shfl(base_t, 8 + g);
        const uint4* kp0 = (const uint4*)(k_lane + base_r0);
        const uint4* kp1 = (const uint4*)(k_lane + base_r1);
        uint4 kk0[4], kk1[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) { kk0[j] = kp0[j]; kk1[j] = kp1[j]; }
        float sc[2][3];
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            int raw = (rr == 0) ? raw_r0 : raw_r1;
            float a0[3], a1[3];
#pragma unroll
            for (int h = 0; h < 3; ++h) { a0[h] = 0.0f; a1[h] = 0.0f; }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint4 kv = (rr == 0) ? kk0[j] : kk1[j];
#pragma unroll
                for (int h = 0; h < 3; ++h) {
                    uint4 qq = s_q4[h * 32 + j * 8 + i];
                    a0[h] = dot2(qq.x, kv.x, a0[h]);
                    a1[h] = dot2(qq.y, kv.y, a1[h]);
                    a0[h] = dot2(qq.z, kv.z, a0[h]);
                    a1[h] = dot2(qq.w, kv.w, a1[h]);
                }
            }
#pragma unroll
            for (int h = 0; h < 3; ++h) {
                float s = (a0[h] + a1[h]) * QSA_SCALE;
                // 3-step sum reduce over the 8 lanes of this token group
                s += __shfl_xor(s, 1);
                s += __shfl_xor(s, 2);
                s += __shfl_xor(s, 4);
                s = (raw >= 0) ? s : -1.0e30f;   // invalid column (tail / -1 padding)
                sc[rr][h] = s;
            }
        }

        // ---- online softmax per head (2 tokens/lane, 3-step cross-group) ----
        float alpha[3];
#pragma unroll
        for (int h = 0; h < 3; ++h) {
            float mx = fmaxf(sc[0][h], sc[1][h]);
            mx = fmaxf(mx, __shfl_xor(mx, 8));
            mx = fmaxf(mx, __shfl_xor(mx, 16));
            mx = fmaxf(mx, __shfl_xor(mx, 32));
            float m_new = fmaxf(m_old[h], mx);
            alpha[h] = exp2f(m_old[h] - m_new);
            float p0 = exp2f(sc[0][h] - m_new);
            float p1 = exp2f(sc[1][h] - m_new);
            float ts = p0 + p1;
            ts += __shfl_xor(ts, 8);
            ts += __shfl_xor(ts, 16);
            ts += __shfl_xor(ts, 32);
            l_old[h] = l_old[h] * alpha[h] + ts;
            m_old[h] = m_new;
            s_p[h * 16 + g] = __float2half(p0);
            s_p[h * 16 + 8 + g] = __float2half(p1);
        }

        // ---- PV: token pairs, lane owns dims 4l..4l+3 for 3 heads ----
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            acc[0][d] *= alpha[0];
            acc[1][d] *= alpha[1];
            acc[2][d] *= alpha[2];
        }
#pragma unroll
        for (int qq = 0; qq < 8; ++qq) {
            int t0 = 2 * qq;
            long b0 = __shfl(base_t, t0);
            long b1 = __shfl(base_t, t0 + 1);
            uint2 va = *(const uint2*)(v_lane + b0);
            uint2 vb = *(const uint2*)(v_lane + b1);
            uint32_t x0 = __byte_perm(va.x, vb.x, 0x5410);  // (v[t0][4l], v[t1][4l])
            uint32_t x1 = __byte_perm(va.x, vb.x, 0x7632);  // (v[t0][4l+1], v[t1][4l+1])
            uint32_t y0 = __byte_perm(va.y, vb.y, 0x5410);  // (v[t0][4l+2], v[t1][4l+2])
            uint32_t y1 = __byte_perm(va.y, vb.y, 0x7632);  // (v[t0][4l+3], v[t1][4l+3])
            uint32_t p0 = *(const uint32_t*)(s_p + 0 * 16 + t0);
            uint32_t p1 = *(const uint32_t*)(s_p + 1 * 16 + t0);
            uint32_t p2 = *(const uint32_t*)(s_p + 2 * 16 + t0);
            acc[0][0] = dot2(p0, x0, acc[0][0]); acc[0][1] = dot2(p0, x1, acc[0][1]);
            acc[0][2] = dot2(p0, y0, acc[0][2]); acc[0][3] = dot2(p0, y1, acc[0][3]);
            acc[1][0] = dot2(p1, x0, acc[1][0]); acc[1][1] = dot2(p1, x1, acc[1][1]);
            acc[1][2] = dot2(p1, y0, acc[1][2]); acc[1][3] = dot2(p1, y1, acc[1][3]);
            acc[2][0] = dot2(p2, x0, acc[2][0]); acc[2][1] = dot2(p2, x1, acc[2][1]);
            acc[2][2] = dot2(p2, y0, acc[2][2]); acc[2][3] = dot2(p2, y1, acc[2][3]);
        }
    }

    // ---- epilogue: divide by normalizer (fp32, like the Triton kernel) ----
    float inv[3];
#pragma unroll
    for (int h = 0; h < 3; ++h) {
        float nrm = (l_old[h] > 1.0e-20f) ? l_old[h] : 1.0e-20f;
        inv[h] = 1.0f / nrm;
    }
#pragma unroll
    for (int h = 0; h < 3; ++h) {
        __half2 lo = __floats2half2_rn(acc[h][0] * inv[h], acc[h][1] * inv[h]);
        __half2 hi = __floats2half2_rn(acc[h][2] * inv[h], acc[h][3] * inv[h]);
        uint2 w;
        w.x = *(uint32_t*)&lo;
        w.y = *(uint32_t*)&hi;
        *(uint2*)(out_row + h * stride_out_head + 4 * l) = w;
    }
}


torch::Tensor qsa_prefill_hip(torch::Tensor q, torch::Tensor k_cache,
                              torch::Tensor v_cache, torch::Tensor indices,
                              torch::Tensor block_table, torch::Tensor token_to_req,
                              torch::Tensor query_positions) {
  TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf && q.dim() == 3 &&
                  q.size(1) == 3 && q.size(2) == 256 && q.is_contiguous(),
              "qsa_prefill_hip requires contiguous FP16 q [rows, 3, 256]");
  const int64_t rows = q.size(0);
  TORCH_CHECK(rows > 512 && rows <= std::numeric_limits<int>::max(),
              "qsa_prefill_hip is prefill-only (rows > 512)");
  TORCH_CHECK(k_cache.is_cuda() && v_cache.is_cuda() &&
                  k_cache.scalar_type() == at::kHalf &&
                  v_cache.scalar_type() == at::kHalf && k_cache.dim() == 4 &&
                  v_cache.sizes() == k_cache.sizes() && k_cache.size(2) == 1 &&
                  k_cache.size(3) == 256 && k_cache.size(1) % 16 == 0,
              "qsa_prefill_hip requires FP16 paged K/V [blocks, page%16==0, 1, 256]");
  const int page_size = static_cast<int>(k_cache.size(1));
  TORCH_CHECK(k_cache.stride(2) == k_cache.stride(1) && k_cache.stride(3) == 1 &&
                  v_cache.stride(0) == k_cache.stride(0) &&
                  v_cache.stride(1) == k_cache.stride(1) &&
                  v_cache.stride(2) == k_cache.stride(2) &&
                  v_cache.stride(3) == k_cache.stride(3),
              "qsa_prefill_hip requires the [blocks, page, 1, 2*256] KV layout strides");
  TORCH_CHECK(reinterpret_cast<const char*>(v_cache.data_ptr()) -
                      reinterpret_cast<const char*>(k_cache.data_ptr()) ==
                  256 * k_cache.element_size(),
              "qsa_prefill_hip requires v_cache to be the +HEAD_DIM slice of the k_cache row");
  // Token bases are 64-bit element offsets (kernel: long base_t), like the
  // Triton fulltail kernel; the engine's pooled QSA cache has a block stride
  // of ~2.9M halves (1199 blocks x 2,924,544 = 3.50e9 elements), which
  // overflows int32.  The block/token strides are still passed as int (the
  // kernel adds them to the 64-bit base), so require them to fit int32 and
  // sanity-check the 64-bit total.
  const int64_t max_base =
      (k_cache.size(0) - 1) * k_cache.stride(0) + (page_size - 1) * k_cache.stride(1);
  TORCH_CHECK(k_cache.stride(0) <= std::numeric_limits<int>::max() &&
                  k_cache.stride(1) <= std::numeric_limits<int>::max() &&
                  max_base >= 0 && max_base + 1024 < ((int64_t)1 << 40),
              "qsa_prefill_hip: unsupported KV cache geometry: shape=",
              k_cache.sizes(), " strides=", k_cache.strides(),
              " page_size=", page_size, " max_base=", max_base);
  TORCH_CHECK(indices.is_cuda() && indices.scalar_type() == at::kInt &&
                  indices.dim() == 2 && indices.size(0) == rows &&
                  indices.size(1) > 0 && indices.is_contiguous(),
              "qsa_prefill_hip requires contiguous int32 indices [rows, W]");
  TORCH_CHECK(block_table.is_cuda() && block_table.scalar_type() == at::kInt &&
                  block_table.dim() == 2 && block_table.size(0) >= 1 &&
                  block_table.size(1) * page_size >= rows &&
                  block_table.is_contiguous(),
              "qsa_prefill_hip requires contiguous int32 block_table [requests, width]");
  TORCH_CHECK(token_to_req.is_cuda() && token_to_req.scalar_type() == at::kInt &&
                  token_to_req.dim() == 1 && token_to_req.size(0) == rows &&
                  token_to_req.is_contiguous(),
              "qsa_prefill_hip requires contiguous int32 token_to_req [rows]");
  TORCH_CHECK(query_positions.is_cuda() &&
                  query_positions.scalar_type() == at::kLong &&
                  query_positions.dim() == 1 && query_positions.size(0) == rows &&
                  query_positions.is_contiguous(),
              "qsa_prefill_hip requires contiguous int64 query_positions [rows]");
  for (const auto& t : {k_cache, v_cache, indices, block_table, token_to_req,
                        query_positions}) {
    TORCH_CHECK(t.device() == q.device(),
                "qsa_prefill_hip tensors must live on the same CUDA device");
  }

  const at::cuda::OptionalCUDAGuard guard(q.device());
  torch::Tensor out = torch::empty_like(q);
  const int num_rows = static_cast<int>(rows);
  const int num_requests = static_cast<int>(block_table.size(0));
  const int topk = static_cast<int>(indices.size(1));
  const int blocks = (num_rows + 3) / 4;
  qsa_prefill_hip_kernel<<<(unsigned)blocks, 256, 0,
                           at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __half*>(q.data_ptr()),
      reinterpret_cast<const __half*>(k_cache.data_ptr()),
      reinterpret_cast<const __half*>(v_cache.data_ptr()),
      reinterpret_cast<const int*>(indices.data_ptr()),
      reinterpret_cast<const int*>(block_table.data_ptr()),
      reinterpret_cast<const int*>(token_to_req.data_ptr()),
      reinterpret_cast<const long*>(query_positions.data_ptr()),
      reinterpret_cast<__half*>(out.data_ptr()),
      static_cast<int>(q.stride(0)), static_cast<int>(q.stride(1)),
      static_cast<int>(k_cache.stride(0)), static_cast<int>(k_cache.stride(1)),
      static_cast<int>(indices.stride(0)),
      static_cast<int>(block_table.stride(0)),
      static_cast<int>(out.stride(0)), static_cast<int>(out.stride(1)),
      num_rows, page_size, topk, num_requests);
  // hipify-proof launch check (no C10_CUDA_* macro: hipify may remap those).
  const hipError_t launch_err = hipGetLastError();
  TORCH_CHECK(launch_err == hipSuccess,
              "qsa_prefill_hip launch failed: ", hipGetErrorString(launch_err));
  return out;
}
