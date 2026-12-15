// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Host-side launcher of the LLMM1 skinny GEMM; kernels in skinny_gemms.cuh.
#include "skinny_gemms.cuh"
#include "ops.h"

template <int Tokens>
__global__ void qwen4exp_hc_down_vec_kernel(
    const half* __restrict__ x, const half* __restrict__ weight,
    half* __restrict__ out, int rows, half* __restrict__ inj_out) {
  const int row = blockIdx.x;
  const auto* xv = reinterpret_cast<const float4*>(x);
  const auto* wv = reinterpret_cast<const float4*>(weight + row * 10240);
  float acc[Tokens][8] = {};
#pragma unroll
  for (int i = threadIdx.x; i < 1280; i += 256) {
    const float4 b = wv[i];
    const half* bh = reinterpret_cast<const half*>(&b);
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
      const float4 a = xv[token * 1280 + i];
      const half* ah = reinterpret_cast<const half*>(&a);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        acc[token][j] += __fmul_rn(__half2float(ah[j]), __half2float(bh[j]));
      }
    }
  }
  __shared__ float partial[Tokens][4];
#pragma unroll
  for (int token = 0; token < Tokens; ++token) {
    const auto& a = acc[token];
    float sum = ((a[0] + a[1]) + (a[2] + a[3])) +
                ((a[4] + a[5]) + (a[6] + a[7]));
    for (int offset = 32; offset; offset >>= 1) sum += __shfl_xor(sum, offset, 64);
    if ((threadIdx.x & 63) == 0) partial[token][threadIdx.x >> 6] = sum;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
      const auto& p = partial[token];
      const half projected = __float2half_rn((p[0] + p[1]) + (p[2] + p[3]));
      if (row < 320) {
        // Retain the projection's FP16 rounding before applying SiLU.
        const float value = __half2float(projected) * 0.25f;
        out[token * rows + row] =
            __float2half_rn(value / (1.f + __expf(-value)));
      } else if (inj_out != nullptr) {
        // Out-param path: the four injection logits go straight into the
        // caller's [tokens, 4] buffer (contiguous rows), so no torch.cat and
        // no narrow view of the projected buffer is needed.
        if (row < 320 + 4) inj_out[token * 4 + (row - 320)] = projected;
      } else {
        out[token * rows + row] = projected;
      }
    }
  }
}

template <int Tokens>
static torch::Tensor qwen4exp_hc_down(torch::Tensor x, torch::Tensor weight,
                                      int64_t rows, half* inj_out = nullptr) {
  auto out = torch::empty({Tokens, rows}, x.options());
  qwen4exp_hc_down_vec_kernel<Tokens>
      <<<(unsigned)rows, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
          reinterpret_cast<const half*>(weight.data_ptr<at::Half>()),
          reinterpret_cast<half*>(out.data_ptr<at::Half>()), (int)rows,
          inj_out);
  return out;
}

torch::Tensor LLMM1(at::Tensor& in_a, at::Tensor& in_b,
                   const int64_t rows_per_block);

template <bool COMBINE>
__global__ void qwen4exp_hc_norm_kernel(
    const half* residual, const half* block, int64_t block_stride,
    const half* injection, int64_t injection_stride, const half* norm,
    half* materialized, half* normalized, float eps, bool shared_norm) {
  constexpr int dim = 2560;
  // One block per (HC branch, token); every token keeps the 1-token math.
  const int branch = blockIdx.x;
  const int token = blockIdx.y;
  residual += token * 4 * dim;
  normalized += token * 4 * dim;
  if constexpr (COMBINE) {
    block += token * block_stride;
    injection += token * injection_stride;
    materialized += token * 4 * dim;
  }
  const int tid = threadIdx.x;
  float scale = 0.f;
  if constexpr (COMBINE) {
    const float logit = __half2float(injection[branch]) * 0.25f;
    scale = 2.f / (1.f + __expf(-logit));
  }
  float values[10];
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < 10; ++i) {
    const int col = tid + i * 256;
    half value = residual[branch * dim + col];
    if constexpr (COMBINE) {
      value = __float2half_rn(__half2float(value) +
                             __half2float(block[col]) * scale);
      materialized[branch * dim + col] = value;
    }
    values[i] = __half2float(value);
    sum += __fmul_rn(values[i], values[i]);
  }
  for (int offset = 32; offset; offset >>= 1) sum += __shfl_xor(sum, offset, 64);
  __shared__ float partial[4];
  if ((tid & 63) == 0) partial[tid >> 6] = sum;
  __syncthreads();
  const float rrms = rsqrtf(((partial[0] + partial[1]) +
                             (partial[2] + partial[3])) / dim + eps);
#pragma unroll
  for (int i = 0; i < 10; ++i) {
    const int col = tid + i * 256;
    const float w = __half2float(norm[(shared_norm ? 0 : branch * dim) + col]);
    const float y = values[i] * rrms;
    normalized[branch * dim + col] = __float2half_rn(fmaf(y, w, y));
  }
}

template <int Tokens>
__global__ void qwen4exp_hc_up_gate_kernel(
    const half* normalized, const half* lowrank, const half* weight,
    half* output) {
  const int col = blockIdx.x;
  const int lane = threadIdx.x;
  const auto* input = reinterpret_cast<const half2*>(lowrank);
  const auto* weights = reinterpret_cast<const float4*>(weight);
  float acc[Tokens][4] = {};
  if (lane < 40) {
#pragma unroll
    for (int branch = 0; branch < 4; ++branch) {
      const float4 packed =
          load_ntmprl(weights + (branch * 2560 + col) * 40 + lane);
      const auto* w = reinterpret_cast<const half2*>(&packed);
#pragma unroll
      for (int token = 0; token < Tokens; ++token) {
        const half2* x = input + token * 168 + lane * 4;
        // Match LLMM1's half2 multiply/FMA chain and FP32 wave reduction.
        half2 product = __hmul2(w[0], x[0]);
        product = __hfma2(w[1], x[1], product);
        product = __hfma2(w[2], x[2], product);
        product = __hfma2(w[3], x[3], product);
        const float2 value = __half22float2(product);
        acc[token][branch] = value.x + value.y;
      }
    }
  }
#pragma unroll
  for (int mask = 32; mask; mask >>= 1) {
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
#pragma unroll
      for (int branch = 0; branch < 4; ++branch) {
        acc[token][branch] += __shfl_xor(acc[token][branch], mask, 64);
      }
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
      float sum = 0.f;
#pragma unroll
      for (int branch = 0; branch < 4; ++branch) {
        const float gate = __half2float(__float2half_rn(acc[token][branch]));
        const float x =
            __half2float(normalized[token * 10240 + branch * 2560 + col]);
        sum += x / (1.f + __expf(-gate));
      }
      output[token * 2560 + col] = __float2half_rn(sum * 0.25f);
    }
  }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> qwen4exp_hc_mix(
    torch::Tensor residual, std::optional<torch::Tensor> block,
    std::optional<torch::Tensor> injection, torch::Tensor norm,
    torch::Tensor down, torch::Tensor up, double eps,
    std::optional<torch::Tensor> out_materialized,
    std::optional<torch::Tensor> out_block,
    std::optional<torch::Tensor> out_injection) {
  // Speculative verification reuses projection weights across its token rows.
  const int64_t tokens = residual.dim() == 2 ? residual.size(0) : 0;
  TORCH_CHECK(residual.is_cuda() && residual.scalar_type() == at::kHalf &&
                  tokens >= 1 && tokens <= 8 && residual.size(1) == 10240 &&
                  residual.is_contiguous(),
              "HC mix requires contiguous FP16 [1..8,10240]");
  const int64_t down_rows = down.size(0);
  TORCH_CHECK(down.dim() == 2 && down.size(1) == 10240 &&
                  (down_rows == 320 || down_rows == 336) &&
                  up.sizes() == at::IntArrayRef({10240, 320}) &&
                  down.is_contiguous() && up.is_contiguous(),
              "HC mix requires the padded 320/4 projection shapes");
  for (const auto& tensor : {norm, down, up}) {
    TORCH_CHECK(tensor.device() == residual.device() &&
                    tensor.scalar_type() == at::kHalf,
                "HC mix weights must be FP16 on the residual GPU");
  }
  TORCH_CHECK(norm.is_contiguous() && (norm.numel() == 2560 || norm.numel() == 10240),
              "Invalid HC mix norm weight");
  TORCH_CHECK(block.has_value() == injection.has_value(),
              "HC mix needs both block and injection or neither");
  if (block.has_value()) {
    TORCH_CHECK(block->sizes() == at::IntArrayRef({tokens, 2560}) &&
                    injection->sizes() == at::IntArrayRef({tokens, 4}) &&
                    block->device() == residual.device() &&
                    injection->device() == residual.device() &&
                    block->scalar_type() == at::kHalf &&
                    injection->scalar_type() == at::kHalf &&
                    block->stride(1) == 1 && injection->stride(1) == 1,
                "Invalid HC mix pending block or injection");
  }
  const at::cuda::OptionalCUDAGuard guard(device_of(residual));
  TORCH_CHECK(std::string(at::cuda::getCurrentDeviceProperties()->gcnArchName)
                      .find("gfx906") == 0,
              "HC decode mix requires gfx906 wave64 execution");
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto check_out = [&](const std::optional<torch::Tensor>& out,
                             at::IntArrayRef shape, const char* name) {
    if (!out.has_value()) return;
    TORCH_CHECK(out->is_cuda() && out->scalar_type() == at::kHalf &&
                    out->is_contiguous() &&
                    out->device() == residual.device() &&
                    out->sizes() == shape,
                "Invalid HC mix out tensor: ", name);
  };
  check_out(out_materialized, {tokens, 10240}, "out_materialized");
  check_out(out_block, {tokens, 2560}, "out_block");
  check_out(out_injection, {tokens, 4}, "out_injection");
  // Out-param path: chunked callers preallocate the merged outputs and pass
  // row slices, so the chunks land in place and no torch.cat runs afterwards.
  auto materialized =
      block.has_value()
          ? (out_materialized.has_value() ? *out_materialized
                                          : torch::empty_like(residual))
          : residual;
  auto normalized = torch::empty_like(residual);
  const auto ptr = [](const torch::Tensor& t) {
    return reinterpret_cast<half*>(t.data_ptr<at::Half>());
  };
  const dim3 norm_grid(4, tokens);
  if (block.has_value()) {
    qwen4exp_hc_norm_kernel<true><<<norm_grid, 256, 0, stream>>>(
        ptr(residual), ptr(*block), block->stride(0), ptr(*injection),
        injection->stride(0), ptr(norm), ptr(materialized), ptr(normalized),
        eps, norm.numel() == 2560);
  } else {
    qwen4exp_hc_norm_kernel<false><<<norm_grid, 256, 0, stream>>>(
        ptr(residual), nullptr, 0, nullptr, 0, ptr(norm), ptr(materialized),
        ptr(normalized), eps, norm.numel() == 2560);
  }
  auto output = out_block.has_value()
                    ? *out_block
                    : torch::empty({tokens, 2560}, residual.options());
  half* inj_out =
      out_injection.has_value()
          ? reinterpret_cast<half*>(out_injection->data_ptr<at::Half>())
          : nullptr;
  const auto project = [&]<int Tokens>() {
    auto projected =
        qwen4exp_hc_down<Tokens>(normalized, down, down_rows, inj_out);
    qwen4exp_hc_up_gate_kernel<Tokens><<<2560, 64, 0, stream>>>(
        ptr(normalized), ptr(projected), ptr(up), ptr(output));
    return projected;
  };
  torch::Tensor projected;
  switch (tokens) {
    case 1: projected = project.template operator()<1>(); break;
    case 2: projected = project.template operator()<2>(); break;
    case 3: projected = project.template operator()<3>(); break;
    case 4: projected = project.template operator()<4>(); break;
    case 5: projected = project.template operator()<5>(); break;
    case 6: projected = project.template operator()<6>(); break;
    case 7: projected = project.template operator()<7>(); break;
    case 8: projected = project.template operator()<8>(); break;
  }
  if (out_injection.has_value()) {
    return {materialized, output, *out_injection};
  }
  return {materialized, output,
          down_rows > 320 ? projected.narrow(1, 320, 4)
                          : projected.narrow(1, 0, 0)};
}


torch::Tensor LLMM1(at::Tensor& in_a, at::Tensor& in_b,
                    const int64_t rows_per_block) {
  auto M = in_a.size(0);
  auto K = in_a.size(1);
  auto N = in_b.size(0);

  TORCH_CHECK(N == 1, "Row number of activation tensor must be 1.");
  TORCH_CHECK(in_a.dtype() == in_b.dtype());
  TORCH_CHECK(in_b.dtype() == torch::kFloat16 ||
              in_b.dtype() == torch::kBFloat16);

  auto out_c = torch::empty(
      {N, M}, torch::TensorOptions().dtype(in_b.dtype()).device(in_b.device()));

  // NUM_TREADS need to be a multiple of WARP_SIZE, as we are using warp shuffle
  // operations.
  const int NUM_THREADS =
      max(rows_per_block * 16,
          K * 2 / 16 % WARP_SIZE == 0
              ? K * 2 / 16
              : K * 2 / 16 + (WARP_SIZE - K * 2 / 16 % WARP_SIZE));

  int NUM_BLOCKS = M / rows_per_block;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(in_b));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  // call the kernel function...
  AT_DISPATCH_REDUCED_FLOATING_TYPES(in_b.scalar_type(), "LLGemm1", [&] {
    auto a_ptr = in_a.data_ptr<scalar_t>();
    auto b_ptr = in_b.data_ptr<scalar_t>();
    auto c_ptr = out_c.data_ptr<scalar_t>();
    if (rows_per_block == 2) {
      LLGemm1_kernel<scalar_t, 2>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    } else if (rows_per_block == 4) {
      LLGemm1_kernel<scalar_t, 4>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    } else if (rows_per_block == 8) {
      LLGemm1_kernel<scalar_t, 8>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    } else if (rows_per_block == 16) {
      LLGemm1_kernel<scalar_t, 16>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    } else {
      NUM_BLOCKS = M / 4;
      LLGemm1_kernel<scalar_t, 4>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    }
  });

  return out_c;
}

// ---------------------------------------------------------------------------
// HC Q8_0 path (VLLM_QWEN4EXP_HC_Q8): the checkpoint stores every HC projection
// as canonical 34-byte ggml block_q8_0; these kernels read that layout directly
// instead of the fp16 copy the loader expands it into, halving the per-token
// weight bytes on the fused HC chain. See docs/gfx906-notes/42_hc_opt.md.
// ---------------------------------------------------------------------------
static constexpr int HC_Q8_BLOCK = 34;

__device__ __forceinline__ const int8_t* hc_q8_qs(const uint8_t* block) {
  return reinterpret_cast<const int8_t*>(block + 2);
}

// canonical ggml quantize_row_q8_0: d = amax/127 (stored fp16), q = round(x/d)
__global__ void qwen4exp_hc_q8_pack_kernel(
    const half* __restrict__ weight, uint8_t* __restrict__ out, int nblocks) {
  const int64_t row = blockIdx.x;
  const half* wrow = weight + row * nblocks * 32;
  uint8_t* orow = out + row * nblocks * HC_Q8_BLOCK;
  for (int b = threadIdx.x; b < nblocks; b += blockDim.x) {
    const half* wb = wrow + b * 32;
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(__half2float(wb[i])));
    const float d = amax / 127.f;
    const float id = d > 0.f ? 1.f / d : 0.f;
    uint8_t* ob = orow + b * HC_Q8_BLOCK;
    *reinterpret_cast<half*>(ob) = __float2half_rn(d);
    int8_t* qs = reinterpret_cast<int8_t*>(ob + 2);
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int q = static_cast<int>(roundf(__half2float(wb[i]) * id));
      qs[i] = static_cast<int8_t>(max(-127, min(127, q)));
    }
  }
}

torch::Tensor qwen4exp_hc_q8_pack(torch::Tensor weight) {
  TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == at::kHalf &&
                  weight.dim() == 2 && weight.is_contiguous() &&
                  weight.size(1) % 32 == 0,
              "HC Q8 pack requires a contiguous FP16 [rows, K%32==0] weight");
  const int64_t rows = weight.size(0);
  const int64_t nblocks = weight.size(1) / 32;
  auto out = torch::empty({rows, nblocks * HC_Q8_BLOCK},
                          weight.options().dtype(at::kByte));
  const at::cuda::OptionalCUDAGuard guard(device_of(weight));
  qwen4exp_hc_q8_pack_kernel<<<rows, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const half*>(weight.data_ptr<at::Half>()),
      reinterpret_cast<uint8_t*>(out.data_ptr<uint8_t>()),
      static_cast<int>(nblocks));
  return out;
}

template <int Tokens>
__global__ void qwen4exp_hc_down_q8_kernel(
    const half* __restrict__ x, const uint8_t* __restrict__ weight,
    half* __restrict__ out, int rows) {
  // One CTA per down/inject row; 4 lanes per 32-weight block, 64 blocks per
  // iteration over the 320 blocks of K=10240.
  const int row = blockIdx.x;
  const uint8_t* wrow = weight + (int64_t)row * 320 * HC_Q8_BLOCK;
  const int lane = threadIdx.x & 3;
  const int group = threadIdx.x >> 2;  // 0..63
  float acc[Tokens] = {};
  for (int b = group; b < 320; b += 64) {
    const uint8_t* blk = wrow + b * HC_Q8_BLOCK;
    const float scale = __half2float(*reinterpret_cast<const half*>(blk));
    const int8_t* qs = hc_q8_qs(blk) + lane * 8;
    float wf[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const char2 c = *reinterpret_cast<const char2*>(qs + 2 * i);
      wf[2 * i] = scale * static_cast<float>(c.x);
      wf[2 * i + 1] = scale * static_cast<float>(c.y);
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
      const float4 a =
          *reinterpret_cast<const float4*>(x + (int64_t)t * 10240 + b * 32 +
                                          lane * 8);
      const half* ah = reinterpret_cast<const half*>(&a);
      float s = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        s = fmaf(wf[j], __half2float(ah[j]), s);
      }
      acc[t] += s;
    }
  }
  // 4-lane group sum, then the 16 groups inside each 64-lane wave.
  const int wave = threadIdx.x >> 6;
#pragma unroll
  for (int t = 0; t < Tokens; ++t) {
    float s = acc[t];
    s += __shfl_xor(s, 1, 64);
    s += __shfl_xor(s, 2, 64);
    s += __shfl_xor(s, 4, 64);
    s += __shfl_xor(s, 8, 64);
    s += __shfl_xor(s, 16, 64);
    s += __shfl_xor(s, 32, 64);
    acc[t] = s;
  }
  __shared__ float partial[8][4];
#pragma unroll
  for (int t = 0; t < Tokens; ++t) {
    if ((threadIdx.x & 63) == 0) partial[t][wave] = acc[t];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
      const auto& p = partial[t];
      const half projected =
          __float2half_rn((p[0] + p[1]) + (p[2] + p[3]));
      if (row < 320) {
        // Retain the projection's FP16 rounding before applying SiLU.
        const float value = __half2float(projected) * 0.25f;
        out[t * rows + row] = __float2half_rn(value / (1.f + __expf(-value)));
      } else {
        out[t * rows + row] = projected;
      }
    }
  }
}

template <int Tokens>
static torch::Tensor qwen4exp_hc_down_q8(torch::Tensor x,
                                         const torch::Tensor& weight,
                                         int64_t rows) {
  auto out = torch::empty({Tokens, rows}, x.options());
  qwen4exp_hc_down_q8_kernel<Tokens>
      <<<(unsigned)rows, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
          reinterpret_cast<const uint8_t*>(weight.data_ptr<uint8_t>()),
          reinterpret_cast<half*>(out.data_ptr<at::Half>()), (int)rows);
  return out;
}

// Signed int8 x int8 dot of four packed bytes (ggml's __dp4a, local copy so
// this translation unit does not pull in ggml-common.h).
static __device__ __forceinline__ int hc_dp4a(const int a, const int b, int c) {
#if __has_builtin(__builtin_amdgcn_sdot4)
  return __builtin_amdgcn_sdot4(a, b, c, false);
#else
  const int8_t* va = reinterpret_cast<const int8_t*>(&a);
  const int8_t* vb = reinterpret_cast<const int8_t*>(&b);
  return c + va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2] + va[3] * vb[3];
#endif
}

template <int Tokens>
__global__ void qwen4exp_hc_up_gate_q8_kernel(
    const half* __restrict__ normalized, const half* __restrict__ lowrank,
    const uint8_t* __restrict__ weight, half* __restrict__ output,
    int64_t lowrank_stride) {
  // One CTA per output column; 64 threads.  The 320-wide low-rank vector is
  // shared by all four branches, so the CTA first quantises it to q8_0 blocks
  // in shared memory (redundant across CTAs, but far cheaper than the dot it
  // feeds) and then runs 8 int32 dp4a per lane instead of 64 scalar ops.
  constexpr int BLOCKS = 10;  // K=320 / 32
  __shared__ half s_scale[8][BLOCKS];
  __shared__ int s_qw[8][BLOCKS][8];  // 32 int8 per block, 4-byte aligned words
  const int lane = threadIdx.x;
  const int col = blockIdx.x;
  // Phase A: 40 lanes = 10 blocks x 4 quarters of 8 values, per token.
  for (int t = 0; t < Tokens; ++t) {
    if (lane < 40) {
      const int b = lane >> 2;
      const int quarter = lane & 3;
      const half* x = lowrank + (int64_t)t * lowrank_stride + b * 32 + quarter * 8;
      float v[8];
      float amax = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v[i] = __half2float(x[i]);
        amax = fmaxf(amax, fabsf(v[i]));
      }
      amax = fmaxf(amax, __shfl_xor(amax, 1, 64));
      amax = fmaxf(amax, __shfl_xor(amax, 2, 64));
      const float d = amax / 127.f;
      const float id = d > 0.f ? 1.f / d : 0.f;
      if (quarter == 0) s_scale[t][b] = __float2half_rn(d);
      int8_t* qsb = reinterpret_cast<int8_t*>(s_qw[t][b]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int q = static_cast<int>(roundf(v[i] * id));
        qsb[quarter * 8 + i] = static_cast<int8_t>(max(-127, min(127, q)));
      }
    }
    __syncthreads();
  }
  // Phase B: lane = (branch << 4) | blk over the 4 x 10 weight blocks.
  const int branch = lane >> 4;
  const int blk = lane & 15;
  float acc[Tokens] = {};
  if (blk < BLOCKS) {
    const uint8_t* wrow =
        weight + (int64_t)(branch * 2560 + col) * BLOCKS * HC_Q8_BLOCK +
        blk * HC_Q8_BLOCK;
    const float dw = __half2float(*reinterpret_cast<const half*>(wrow));
    const int8_t* wq = hc_q8_qs(wrow);
    int wv[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint16_t* p = reinterpret_cast<const uint16_t*>(wq + 4 * j);
      wv[j] = (int)p[0] | ((int)p[1] << 16);
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
      const int* xw = s_qw[t][blk];
      int sumi = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) sumi = hc_dp4a(wv[j], xw[j], sumi);
      acc[t] = dw * __half2float(s_scale[t][blk]) * static_cast<float>(sumi);
    }
  }
  // Sum the 10 active lanes of each 16-lane branch group (inactive lanes are 0).
#pragma unroll
  for (int t = 0; t < Tokens; ++t) {
    float s = acc[t];
    s += __shfl_xor(s, 1, 64);
    s += __shfl_xor(s, 2, 64);
    s += __shfl_xor(s, 4, 64);
    s += __shfl_xor(s, 8, 64);
    acc[t] = s;
  }
  // Gather the four branch sums with every lane active (divergent shuffles are
  // undefined), then lane 0 writes the mixed output.
#pragma unroll
  for (int t = 0; t < Tokens; ++t) {
    float branch_sum[4];
    branch_sum[0] = acc[t];
#pragma unroll
    for (int branch_id = 1; branch_id < 4; ++branch_id) {
      branch_sum[branch_id] = __shfl_xor(acc[t], branch_id * 16, 64);
    }
    if (lane == 0) {
      float sum = 0.f;
#pragma unroll
      for (int branch_id = 0; branch_id < 4; ++branch_id) {
        // Match the FP16 gate rounding of the fused FP16 kernel.
        const float gate = __half2float(__float2half_rn(branch_sum[branch_id]));
        const float xv =
            __half2float(normalized[t * 10240 + branch_id * 2560 + col]);
        sum += xv / (1.f + __expf(-gate));
      }
      output[t * 2560 + col] = __float2half_rn(sum * 0.25f);
    }
  }
}


std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> qwen4exp_hc_mix_q8(
    torch::Tensor residual, std::optional<torch::Tensor> block,
    std::optional<torch::Tensor> injection, torch::Tensor norm,
    torch::Tensor down_q8, torch::Tensor up_q8, double eps) {
  const int64_t tokens = residual.dim() == 2 ? residual.size(0) : 0;
  TORCH_CHECK(residual.is_cuda() && residual.scalar_type() == at::kHalf &&
                  tokens >= 1 && tokens <= 8 && residual.size(1) == 10240 &&
                  residual.is_contiguous(),
              "HC Q8 mix requires contiguous FP16 [1..8,10240]");
  const int64_t down_rows = down_q8.size(0);
  TORCH_CHECK(down_q8.is_cuda() && down_q8.scalar_type() == at::kByte &&
                  down_q8.dim() == 2 && down_q8.size(1) == 320 * HC_Q8_BLOCK &&
                  down_q8.is_contiguous() &&
                  (down_rows == 320 || down_rows == 324 || down_rows == 336),
              "HC Q8 mix requires packed down weights [rows,10880], rows 320/324/336");
  TORCH_CHECK(up_q8.is_cuda() && up_q8.scalar_type() == at::kByte &&
                  up_q8.dim() == 2 && up_q8.size(0) == 10240 &&
                  up_q8.size(1) == 10 * HC_Q8_BLOCK && up_q8.is_contiguous(),
              "HC Q8 mix requires packed up weights [10240,340]");
  for (const auto& tensor : {norm, down_q8, up_q8}) {
    TORCH_CHECK(tensor.device() == residual.device(),
                "HC Q8 mix weights must live on the residual GPU");
  }
  TORCH_CHECK(norm.scalar_type() == at::kHalf &&
                  norm.is_contiguous() &&
                  (norm.numel() == 2560 || norm.numel() == 10240),
              "Invalid HC Q8 mix norm weight");
  TORCH_CHECK(block.has_value() == injection.has_value(),
              "HC Q8 mix needs both block and injection or neither");
  if (block.has_value()) {
    TORCH_CHECK(block->sizes() == at::IntArrayRef({tokens, 2560}) &&
                    injection->sizes() == at::IntArrayRef({tokens, 4}) &&
                    block->device() == residual.device() &&
                    injection->device() == residual.device() &&
                    block->scalar_type() == at::kHalf &&
                    injection->scalar_type() == at::kHalf &&
                    block->stride(1) == 1 && injection->stride(1) == 1,
                "Invalid HC Q8 mix pending block or injection");
  }
  const at::cuda::OptionalCUDAGuard guard(device_of(residual));
  TORCH_CHECK(std::string(at::cuda::getCurrentDeviceProperties()->gcnArchName)
                      .find("gfx906") == 0,
              "HC Q8 decode mix requires gfx906 wave64 execution");
  const auto stream = at::cuda::getCurrentCUDAStream();
  auto materialized = block.has_value() ? torch::empty_like(residual) : residual;
  auto normalized = torch::empty_like(residual);
  const auto ptr = [](const torch::Tensor& t) {
    return reinterpret_cast<half*>(t.data_ptr<at::Half>());
  };
  const dim3 norm_grid(4, tokens);
  if (block.has_value()) {
    qwen4exp_hc_norm_kernel<true><<<norm_grid, 256, 0, stream>>>(
        ptr(residual), ptr(*block), block->stride(0), ptr(*injection),
        injection->stride(0), ptr(norm), ptr(materialized), ptr(normalized),
        eps, norm.numel() == 2560);
  } else {
    qwen4exp_hc_norm_kernel<false><<<norm_grid, 256, 0, stream>>>(
        ptr(residual), nullptr, 0, nullptr, 0, ptr(norm), ptr(materialized),
        ptr(normalized), eps, norm.numel() == 2560);
  }
  auto output = torch::empty({tokens, 2560}, residual.options());
  torch::Tensor projected;
  const auto q8 = [&]<int Tokens>() {
    auto proj = qwen4exp_hc_down_q8<Tokens>(normalized, down_q8, down_rows);
    qwen4exp_hc_up_gate_q8_kernel<Tokens><<<2560, 64, 0, stream>>>(
        ptr(normalized), ptr(proj), reinterpret_cast<const uint8_t*>(
                                       up_q8.data_ptr<uint8_t>()),
        ptr(output), down_rows);
    return proj;
  };
  switch (tokens) {
    case 1: projected = q8.template operator()<1>(); break;
    case 2: projected = q8.template operator()<2>(); break;
    case 3: projected = q8.template operator()<3>(); break;
    case 4: projected = q8.template operator()<4>(); break;
    case 5: projected = q8.template operator()<5>(); break;
    case 6: projected = q8.template operator()<6>(); break;
    case 7: projected = q8.template operator()<7>(); break;
    case 8: projected = q8.template operator()<8>(); break;
  }
  // The two-stage form needs rows 320..323 (injection); the final mixer
  // (use_combine=False) has a 320-row down projection and no injection.
  return {materialized, output,
          down_rows > 320 ? projected.narrow(1, 320, 4)
                          : projected.narrow(1, 0, 0)};
}

// Reverse of qwen4exp_hc_q8_pack, used by the "drop fp16" variant to serve the
// >8-row (prefill) HC path from the packed copy.
__global__ void qwen4exp_hc_q8_dequant_kernel(
    const uint8_t* __restrict__ q8, half* __restrict__ out, int nblocks) {
  const int64_t row = blockIdx.x;
  const uint8_t* qrow = q8 + row * nblocks * HC_Q8_BLOCK;
  half* orow = out + row * nblocks * 32;
  for (int b = threadIdx.x; b < nblocks; b += blockDim.x) {
    const uint8_t* blk = qrow + b * HC_Q8_BLOCK;
    const float scale = __half2float(*reinterpret_cast<const half*>(blk));
    const int8_t* qs = hc_q8_qs(blk);
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      orow[b * 32 + i] = __float2half_rn(scale * static_cast<float>(qs[i]));
    }
  }
}

torch::Tensor qwen4exp_hc_q8_dequant(torch::Tensor q8) {
  TORCH_CHECK(q8.is_cuda() && q8.scalar_type() == at::kByte && q8.dim() == 2 &&
                  q8.is_contiguous() && q8.size(1) % HC_Q8_BLOCK == 0,
              "HC Q8 dequant requires a contiguous packed [rows, blocks*34] tensor");
  const int64_t rows = q8.size(0);
  const int64_t nblocks = q8.size(1) / HC_Q8_BLOCK;
  auto out = torch::empty({rows, nblocks * 32},
                          q8.options().dtype(at::kHalf));
  const at::cuda::OptionalCUDAGuard guard(device_of(q8));
  qwen4exp_hc_q8_dequant_kernel<<<rows, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint8_t*>(q8.data_ptr<uint8_t>()),
      reinterpret_cast<half*>(out.data_ptr<at::Half>()),
      static_cast<int>(nblocks));
  return out;
}
