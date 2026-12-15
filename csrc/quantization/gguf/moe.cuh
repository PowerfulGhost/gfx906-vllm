#include <cstdlib>

#include "moe_common.cuh"

#if defined(USE_ROCM)
  #define MOE_X_Q4_0 8
  #define MOE_Y_Q4_0 128
  #define NWARPS_Q4_0 8
#else
  #define MOE_X_Q4_0 4
  #define MOE_Y_Q4_0 32
  #define NWARPS_Q4_0 4
#endif

template <typename scalar_t, bool need_check>
static __global__ void
#if defined(USE_ROCM)
__launch_bounds__(WARP_SIZE_GGUF* NWARPS_Q4_0, 2)
#endif
    moe_q4_0(const void* __restrict__ vx, const void* __restrict__ vy,
             scalar_t* __restrict__ dst, const int* sorted_token_ids,
             const int* expert_ids, const int* num_tokens_post_padded,
             const int exp_stride, const int ncols_x, const int nrows_x,
             const int ncols_y, const int nrows_y, const int nrows_dst,
             const int top_k) {
  const int mmq_x = MOE_X_Q4_0;
  const int mmq_y = MOE_Y_Q4_0;
  const int nwarps = NWARPS_Q4_0;

  moe_q<scalar_t, QK4_0, QR4_0, QI4_0, true, block_q4_0, mmq_x, mmq_y, nwarps,
        allocate_tiles_q4_0<mmq_y>, load_tiles_q4_0<mmq_y, nwarps, need_check>,
        VDR_Q4_0_Q8_1_MMQ, vec_dot_q4_0_q8_1_mul_mat>(
      vx, vy, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
      exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
}

template <typename scalar_t>
static void ggml_moe_q4_0_q8_1_cuda(
    const void* inp, const void* w, scalar_t* dst, const int* sorted_token_ids,
    const int* expert_ids, const int* num_tokens_post_padded,
    const int exp_stride, const int ncols_x, const int nrows_x,
    const int ncols_y, const int nrows_y, const int nrows_dst, const int top_k,
    const int tokens_post_padded, cudaStream_t stream) {
  int mmq_x = MOE_X_Q4_0;
  int mmq_y = MOE_Y_Q4_0;
  int nwarps = NWARPS_Q4_0;

  const int block_num_x = (nrows_x + mmq_y - 1) / mmq_y;
  const int block_num_y = (tokens_post_padded) / mmq_x;
  const dim3 block_nums(block_num_x, block_num_y, 1);
  const dim3 block_dims(WARP_SIZE_GGUF, nwarps, 1);

  if (nrows_x % mmq_y == 0) {
    constexpr bool need_check = false;
    moe_q4_0<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  } else {
    constexpr bool need_check = true;
    moe_q4_0<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  }
}

#if defined(USE_ROCM)
  #define MOE_X_Q4_1 8
  #define MOE_Y_Q4_1 128
  #define NWARPS_Q4_1 8
#else
  #define MOE_X_Q4_1 4
  #define MOE_Y_Q4_1 32
  #define NWARPS_Q4_1 4
#endif

template <typename scalar_t, bool need_check>
static __global__ void
#if defined(USE_ROCM)
__launch_bounds__(WARP_SIZE_GGUF* NWARPS_Q4_1, 2)
#endif
    moe_q4_1(const void* __restrict__ vx, const void* __restrict__ vy,
             scalar_t* __restrict__ dst, const int* sorted_token_ids,
             const int* expert_ids, const int* num_tokens_post_padded,
             const int exp_stride, const int ncols_x, const int nrows_x,
             const int ncols_y, const int nrows_y, const int nrows_dst,
             const int top_k) {
  const int mmq_x = MOE_X_Q4_1;
  const int mmq_y = MOE_Y_Q4_1;
  const int nwarps = NWARPS_Q4_1;

  moe_q<scalar_t, QK4_1, QR4_1, QI4_1, true, block_q4_1, mmq_x, mmq_y, nwarps,
        allocate_tiles_q4_1<mmq_y>, load_tiles_q4_1<mmq_y, nwarps, need_check>,
        VDR_Q4_1_Q8_1_MMQ, vec_dot_q4_1_q8_1_mul_mat>(
      vx, vy, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
      exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
}

template <typename scalar_t>
static void ggml_moe_q4_1_q8_1_cuda(
    const void* inp, const void* w, scalar_t* dst, const int* sorted_token_ids,
    const int* expert_ids, const int* num_tokens_post_padded,
    const int exp_stride, const int ncols_x, const int nrows_x,
    const int ncols_y, const int nrows_y, const int nrows_dst, const int top_k,
    const int tokens_post_padded, cudaStream_t stream) {
  int mmq_x = MOE_X_Q4_1;
  int mmq_y = MOE_Y_Q4_1;
  int nwarps = NWARPS_Q4_1;

  const int block_num_x = (nrows_x + mmq_y - 1) / mmq_y;
  const int block_num_y = (tokens_post_padded) / mmq_x;
  const dim3 block_nums(block_num_x, block_num_y, 1);
  const dim3 block_dims(WARP_SIZE_GGUF, nwarps, 1);

  if (nrows_x % mmq_y == 0) {
    constexpr bool need_check = false;
    moe_q4_1<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  } else {
    constexpr bool need_check = true;
    moe_q4_1<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  }
}

#if defined(USE_ROCM)
  #define MOE_X_Q5_0 8
  #define MOE_Y_Q5_0 128
  #define NWARPS_Q5_0 8
#else
  #define MOE_X_Q5_0 4
  #define MOE_Y_Q5_0 32
  #define NWARPS_Q5_0 4
#endif

template <typename scalar_t, bool need_check>
static __global__ void
#if defined(USE_ROCM)
__launch_bounds__(WARP_SIZE_GGUF* NWARPS_Q5_0, 2)
#endif
    moe_q5_0(const void* __restrict__ vx, const void* __restrict__ vy,
             scalar_t* __restrict__ dst, const int* sorted_token_ids,
             const int* expert_ids, const int* num_tokens_post_padded,
             const int exp_stride, const int ncols_x, const int nrows_x,
             const int ncols_y, const int nrows_y, const int nrows_dst,
             const int top_k) {
  const int mmq_x = MOE_X_Q5_0;
  const int mmq_y = MOE_Y_Q5_0;
  const int nwarps = NWARPS_Q5_0;

  moe_q<scalar_t, QK5_0, QR5_0, QI5_0, false, block_q5_0, mmq_x, mmq_y, nwarps,
        allocate_tiles_q5_0<mmq_y>, load_tiles_q5_0<mmq_y, nwarps, need_check>,
        VDR_Q5_0_Q8_1_MMQ, vec_dot_q5_0_q8_1_mul_mat>(
      vx, vy, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
      exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
}

template <typename scalar_t>
static void ggml_moe_q5_0_q8_1_cuda(
    const void* inp, const void* w, scalar_t* dst, const int* sorted_token_ids,
    const int* expert_ids, const int* num_tokens_post_padded,
    const int exp_stride, const int ncols_x, const int nrows_x,
    const int ncols_y, const int nrows_y, const int nrows_dst, const int top_k,
    const int tokens_post_padded, cudaStream_t stream) {
  const int mmq_x = MOE_X_Q5_0;
  const int mmq_y = MOE_Y_Q5_0;
  const int nwarps = NWARPS_Q5_0;

  const int block_num_x = (nrows_x + mmq_y - 1) / mmq_y;
  const int block_num_y = (tokens_post_padded) / mmq_x;
  const dim3 block_nums(block_num_x, block_num_y, 1);
  const dim3 block_dims(WARP_SIZE_GGUF, nwarps, 1);

  if (nrows_x % mmq_y == 0) {
    constexpr bool need_check = false;
    moe_q5_0<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  } else {
    constexpr bool need_check = true;
    moe_q5_0<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  }
}

#if defined(USE_ROCM)
  #define MOE_X_Q5_1 8
  #define MOE_Y_Q5_1 128
  #define NWARPS_Q5_1 8
#else
  #define MOE_X_Q5_1 4
  #define MOE_Y_Q5_1 32
  #define NWARPS_Q5_1 4
#endif

template <typename scalar_t, bool need_check>
static __global__ void
#if defined(USE_ROCM)
__launch_bounds__(WARP_SIZE_GGUF* NWARPS_Q5_1, 2)
#endif
    moe_q5_1(const void* __restrict__ vx, const void* __restrict__ vy,
             scalar_t* __restrict__ dst, const int* sorted_token_ids,
             const int* expert_ids, const int* num_tokens_post_padded,
             const int exp_stride, const int ncols_x, const int nrows_x,
             const int ncols_y, const int nrows_y, const int nrows_dst,
             const int top_k) {
  const int mmq_x = MOE_X_Q5_1;
  const int mmq_y = MOE_Y_Q5_1;
  const int nwarps = NWARPS_Q5_1;

  moe_q<scalar_t, QK5_1, QR5_1, QI5_1, true, block_q5_1, mmq_x, mmq_y, nwarps,
        allocate_tiles_q5_1<mmq_y>, load_tiles_q5_1<mmq_y, nwarps, need_check>,
        VDR_Q5_1_Q8_1_MMQ, vec_dot_q5_1_q8_1_mul_mat>(
      vx, vy, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
      exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
}

template <typename scalar_t>
static void ggml_moe_q5_1_q8_1_cuda(
    const void* inp, const void* w, scalar_t* dst, const int* sorted_token_ids,
    const int* expert_ids, const int* num_tokens_post_padded,
    const int exp_stride, const int ncols_x, const int nrows_x,
    const int ncols_y, const int nrows_y, const int nrows_dst, const int top_k,
    const int tokens_post_padded, cudaStream_t stream) {
  const int mmq_x = MOE_X_Q5_1;
  const int mmq_y = MOE_Y_Q5_1;
  const int nwarps = NWARPS_Q5_1;

  const int block_num_x = (nrows_x + mmq_y - 1) / mmq_y;
  const int block_num_y = (tokens_post_padded) / mmq_x;
  const dim3 block_nums(block_num_x, block_num_y, 1);
  const dim3 block_dims(WARP_SIZE_GGUF, nwarps, 1);

  if (nrows_x % mmq_y == 0) {
    constexpr bool need_check = false;
    moe_q5_1<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  } else {
    constexpr bool need_check = true;
    moe_q5_1<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  }
}

#if defined(USE_ROCM)
  #define MOE_X_Q8_0 8
  #define MOE_Y_Q8_0 128
  #define NWARPS_Q8_0 8
#else
  #define MOE_X_Q8_0 4
  #define MOE_Y_Q8_0 32
  #define NWARPS_Q8_0 4
#endif

template <typename scalar_t, bool need_check>
static __global__ void
#if defined(USE_ROCM)
__launch_bounds__(WARP_SIZE_GGUF* NWARPS_Q8_0, 2)
#endif
    moe_q8_0(const void* __restrict__ vx, const void* __restrict__ vy,
             scalar_t* __restrict__ dst, const int* sorted_token_ids,
             const int* expert_ids, const int* num_tokens_post_padded,
             const int exp_stride, const int ncols_x, const int nrows_x,
             const int ncols_y, const int nrows_y, const int nrows_dst,
             const int top_k) {
  const int mmq_x = MOE_X_Q8_0;
  const int mmq_y = MOE_Y_Q8_0;
  const int nwarps = NWARPS_Q8_0;

  moe_q<scalar_t, QK8_0, QR8_0, QI8_0, false, block_q8_0, mmq_x, mmq_y, nwarps,
        allocate_tiles_q8_0<mmq_y>, load_tiles_q8_0<mmq_y, nwarps, need_check>,
        VDR_Q8_0_Q8_1_MMQ, vec_dot_q8_0_q8_1_mul_mat>(
      vx, vy, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
      exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
}


// ---------------------------------------------------------------------------
// gfx906 MoE Q8_0 two-phase loader (VLLM_GFX906_MOE_TWO_PHASE=1, default OFF).
//
// The legacy moe_q8_0 loader (load_tiles_q8_0) streams VRAM -> LDS inside the
// K loop, so the global weight loads and the dp4a compute are serialized.
// This variant stages the next 128-K chunk in registers (VRAM -> regs) before
// the current chunk's dot loop and writes the registers into the same LDS
// tile at the top of the next iteration -- the software-pipelined pattern of
// the repacked dense MMQ (mmq_mi50.cuh).  Tile, LDS layout and per-output
// accumulation order are identical, so the output is BITWISE IDENTICAL to
// moe_q8_0.
//
// L1 (MI50, T=4096 topk=10, w1 [512,192,2560] / w2 [512,2560,96] Q8_0):
//   w1 8.57-8.75 -> 6.90-7.05 ms/layer (-19.4..-21.0 %), w2 3.685 -> 3.52 ms
//   (-4.5 %), pair -15 %; loader-only is 50/54 % of the current kernel;
//   outputs bitwise identical (0/7.86M and 0/104.86M), vs dequant ref 4.8e-4
//   max rel.  notes/33 s16.  w2 has one K chunk (K=96) so only the register
//   staging applies there.
#define MOE_TP_ROWS_PER_THREAD (MOE_Y_Q8_0 / NWARPS_Q8_0)
#define MOE_TP_SCALES_PER_THREAD (MOE_Y_Q8_0 / (NWARPS_Q8_0 * QI8_0))

template <typename scalar_t, bool need_check>
static __global__ void
#if defined(USE_ROCM)
__launch_bounds__(WARP_SIZE_GGUF* NWARPS_Q8_0, 2)
#endif
    moe_q8_0_twophase(const void* __restrict__ vx, const void* __restrict__ vy,
                      scalar_t* __restrict__ dst,
                      const int* __restrict__ sorted_token_ids,
                      const int* __restrict__ expert_ids,
                      const int* __restrict__ num_tokens_post_padded,
                      const int exp_stride, const int ncols_x,
                      const int nrows_x, const int ncols_y, const int nrows_y,
                      const int nrows_dst, const int top_k) {
  constexpr int mmq_x = MOE_X_Q8_0;
  constexpr int mmq_y = MOE_Y_Q8_0;
  constexpr int nwarps = NWARPS_Q8_0;
  const int tx = threadIdx.x, ty = threadIdx.y;

  const int blocks_per_row_x = ncols_x / QK8_0;
  const int blocks_per_col_y = nrows_y / QK8_1;
  const int blocks_per_warp = WARP_SIZE_GGUF / QI8_0;

  const int ncols_dst = ncols_y * top_k;
  const auto row_dst_0 = blockIdx.x * mmq_y;
  const int& row_x_0 = row_dst_0;
  const auto col_dst_0 = blockIdx.y * mmq_x;
  if (col_dst_0 >= num_tokens_post_padded[0]) return;
  const int exp_idx = expert_ids[blockIdx.y];
  if (exp_idx < 0) return;

  int token_offs[mmq_x / nwarps];
  for (int i = 0; i < mmq_x; i += nwarps) {
    token_offs[i / nwarps] = sorted_token_ids[col_dst_0 + ty + i];
  }

  const block_q8_0* x = (const block_q8_0*)((char*)vx + exp_idx * exp_stride);
  const block_q8_1* y = (const block_q8_1*)(vy);

  int* tile_x_ql = nullptr;
  half2* tile_x_dm = nullptr;
  int* tile_x_qh = nullptr;
  int* tile_x_sc = nullptr;
  allocate_tiles_q8_0<mmq_y>(&tile_x_ql, &tile_x_dm, &tile_x_qh, &tile_x_sc);
  float* x_dmf = (float*)tile_x_dm;

  __shared__ int tile_y_qs[mmq_x * WARP_SIZE_GGUF];
  __shared__ half2 tile_y_ds[mmq_x * WARP_SIZE_GGUF / QI8_1];
  float* y_dsf = (float*)tile_y_ds;

  float sum[mmq_y / WARP_SIZE_GGUF][mmq_x / nwarps] = {{0.0f}};

  int r_ql[MOE_TP_ROWS_PER_THREAD];
  float r_d[MOE_TP_SCALES_PER_THREAD];
  int r_y = 0;
  float r_yds = 0.0f;

  const int i_max = nrows_x - row_x_0 - 1;
  const int kbx = tx / QI8_0;
  const int kqsx = tx % QI8_0;
  const int blocks_per_tile_x_row = WARP_SIZE_GGUF / QI8_0;
  const int kbxd = tx % blocks_per_tile_x_row;
  const int col_y_eff = token_offs[0] / top_k;

  auto load_chunk = [&](int ib0) {
    const int blocks_left = blocks_per_row_x - ib0;
    const block_q8_0* bx0 = x + row_x_0 * blocks_per_row_x + ib0;
    if (kbx < blocks_left) {
#pragma unroll
      for (int r = 0; r < MOE_TP_ROWS_PER_THREAD; ++r) {
        int i = r * nwarps + ty;
        if (need_check) i = min(i, i_max);
        r_ql[r] = get_int_from_int8((bx0 + i * blocks_per_row_x + kbx)->qs, kqsx);
      }
    } else {
#pragma unroll
      for (int r = 0; r < MOE_TP_ROWS_PER_THREAD; ++r) r_ql[r] = 0;
    }
    if (kbxd < blocks_left) {
#pragma unroll
      for (int s = 0; s < MOE_TP_SCALES_PER_THREAD; ++s) {
        int i = s * (nwarps * QI8_0) + ty * QI8_0 + tx / blocks_per_tile_x_row;
        if (need_check) i = min(i, i_max);
        r_d[s] = __half2float((bx0 + i * blocks_per_row_x + kbxd)->d);
      }
    } else {
#pragma unroll
      for (int s = 0; s < MOE_TP_SCALES_PER_THREAD; ++s) r_d[s] = 0.0f;
    }
    {
      const int kb_ = tx / QI8_1;
      const int block_x = ib0 * (QK8_0 / QK8_1) + kb_;
      if (col_y_eff < ncols_y && block_x < blocks_per_col_y) {
        const block_q8_1* by0 = &y[col_y_eff * blocks_per_col_y + block_x];
        r_y = get_int_from_int8_aligned(by0->qs, tx % QI8_1);
        if (tx % QI8_1 == 0) r_yds = __low2float(by0->ds);
      } else {
        r_y = 0;
        r_yds = 0.0f;
      }
    }
  };

  auto store_chunk = [&](int ib0) {
    (void)ib0;
#pragma unroll
    for (int r = 0; r < MOE_TP_ROWS_PER_THREAD; ++r) {
      int i = r * nwarps + ty;
      if (need_check) i = min(i, i_max);
      tile_x_ql[i * (WARP_SIZE_GGUF + 1) + tx] = r_ql[r];
    }
#pragma unroll
    for (int s = 0; s < MOE_TP_SCALES_PER_THREAD; ++s) {
      int i = s * (nwarps * QI8_0) + ty * QI8_0 + tx / blocks_per_tile_x_row;
      if (need_check) i = min(i, i_max);
      x_dmf[i * (WARP_SIZE_GGUF / QI8_0) + i / QI8_0 + kbxd] = r_d[s];
    }
    tile_y_qs[ty * WARP_SIZE_GGUF + tx] = r_y;
    if (tx % QI8_1 == 0) {
      y_dsf[ty * (WARP_SIZE_GGUF / QI8_1) + tx / QI8_1] = r_yds;
    }
  };

  load_chunk(0);
  for (int ib0 = 0; ib0 < blocks_per_row_x; ib0 += blocks_per_warp) {
    store_chunk(ib0);
    __syncthreads();
    if (ib0 + blocks_per_warp < blocks_per_row_x) {
      load_chunk(ib0 + blocks_per_warp);
    }
    for (int k = 0; k < WARP_SIZE_GGUF; k += VDR_Q8_0_Q8_1_MMQ) {
#pragma unroll
      for (int j = 0; j < mmq_x; j += nwarps) {
#pragma unroll
        for (int i = 0; i < mmq_y; i += WARP_SIZE_GGUF) {
          sum[i / WARP_SIZE_GGUF][j / nwarps] +=
              vec_dot_q8_0_q8_1_mul_mat(tile_x_ql, tile_x_dm, tile_x_qh,
                                        tile_x_sc, tile_y_qs, tile_y_ds,
                                        tx + i, ty + j, k);
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < mmq_x; j += nwarps) {
    const int col_dst = token_offs[j / nwarps];
    if (col_dst >= ncols_dst) return;
#pragma unroll
    for (int i = 0; i < mmq_y; i += WARP_SIZE_GGUF) {
      const auto row_dst = row_dst_0 + tx + i;
      if (row_dst >= nrows_dst) continue;
      dst[col_dst * nrows_dst + row_dst] = sum[i / WARP_SIZE_GGUF][j / nwarps];
    }
  }
}


// ---------------------------------------------------------------------------
// gfx906 MoE Q8_0 w2 expert loop (VLLM_GFX906_MOE_W2_LOOP=CHUNK, default OFF).
//
// The two-phase loader still loads the 128-row weight tile once per 8-token
// block.  For the down projection the TP8 shard has K <= 128 (96 columns = 3
// Q8_0 blocks), so a block does one 13 KB weight load and ~24 dp4a per thread;
// with ~80 tokens per expert the same 261 KB of w2 is streamed ~10.9x per
// layer (1.40 GB load volume vs 134 MB unique).  Here one block loads the
// 128-row tile ONCE into the same LDS layout and walks CHUNK consecutive token
// blocks, reloading the weights only when expert_ids changes inside the chunk
// (no chunk table: only the launch grid changes, grid.y = ceil(nblocks/CHUNK)),
// and the dot loop stops after the real K blocks instead of the padded 4th
// one.  Tile, LDS layout and per-output accumulation order are unchanged, so
// the output is BITWISE IDENTICAL to moe_q8_0_twophase.
// L1 (MI50, T=4096 topk=10, w2 [512,2560,96]): 3.516 -> 2.35 ms/layer CH8 and
// 2.17 ms CH16 (expert-aligned); probe baseline 3.516 vs engine 3.90 ms.
// ---------------------------------------------------------------------------
template <typename scalar_t, bool need_check, int CHUNK>
static __global__ void
#if defined(USE_ROCM)
__launch_bounds__(WARP_SIZE_GGUF* NWARPS_Q8_0, 2)
#endif
    moe_q8_0_expert_loop(const void* __restrict__ vx, const void* __restrict__ vy,
                         scalar_t* __restrict__ dst,
                         const int* __restrict__ sorted_token_ids,
                         const int* __restrict__ expert_ids,
                         const int* __restrict__ num_tokens_post_padded,
                         const int nblocks_cap, const int exp_stride,
                         const int ncols_x, const int nrows_x, const int ncols_y,
                         const int nrows_y, const int nrows_dst, const int top_k) {
  constexpr int mmq_x = MOE_X_Q8_0;
  constexpr int mmq_y = MOE_Y_Q8_0;
  constexpr int nwarps = NWARPS_Q8_0;
  constexpr int qi = QI8_0;
  constexpr int vdr = VDR_Q8_0_Q8_1_MMQ;
  const int tx = threadIdx.x, ty = threadIdx.y;

  const int blocks_per_row_x = ncols_x / QK8_0;
  const int blocks_per_col_y = nrows_y / QK8_1;
  const int ncols_dst = ncols_y * top_k;
  const int nblocks = min(num_tokens_post_padded[0] / mmq_x, nblocks_cap);
  const int y0 = (int)blockIdx.y * CHUNK;
  const int len = min(CHUNK, nblocks - y0);
  if (len <= 0) return;
  const auto row_dst_0 = blockIdx.x * mmq_y;
  const int row_x_0 = row_dst_0;
  const int i_max = nrows_x - row_x_0 - 1;

  int* tile_x_ql = nullptr;
  half2* tile_x_dm = nullptr;
  int* tile_x_qh = nullptr;
  int* tile_x_sc = nullptr;
  allocate_tiles_q8_0<mmq_y>(&tile_x_ql, &tile_x_dm, &tile_x_qh, &tile_x_sc);
  float* x_dmf = (float*)tile_x_dm;
  __shared__ int tile_y_qs[mmq_x * WARP_SIZE_GGUF];
  __shared__ half2 tile_y_ds[mmq_x * WARP_SIZE_GGUF / QI8_1];
  float* y_dsf = (float*)tile_y_ds;

  // Whole row fits one K chunk (caller gates on ncols_x <= 4 blocks).
  const int k_end = min(WARP_SIZE_GGUF, blocks_per_row_x * qi);
  int cur_e = -1;

  auto load_weights = [&](int e) {
    const block_q8_0* bx =
        (const block_q8_0*)((const char*)vx + (int64_t)e * exp_stride) +
        row_x_0 * blocks_per_row_x;
    if (tx / qi < blocks_per_row_x) {
#pragma unroll
      for (int r = 0; r < mmq_y / nwarps; ++r) {
        int i = r * nwarps + ty;
        if (need_check) i = min(i, i_max);
        tile_x_ql[i * (WARP_SIZE_GGUF + 1) + tx] =
            get_int_from_int8((bx + i * blocks_per_row_x + tx / qi)->qs, tx % qi);
      }
    } else {
#pragma unroll
      for (int r = 0; r < mmq_y / nwarps; ++r) {
        int i = r * nwarps + ty;
        tile_x_ql[i * (WARP_SIZE_GGUF + 1) + tx] = 0;
      }
    }
    const int blocks_per_tile_x_row = WARP_SIZE_GGUF / qi;
    const int kbxd = tx % blocks_per_tile_x_row;
    if (kbxd < blocks_per_row_x) {
#pragma unroll
      for (int s = 0; s < mmq_y / (nwarps * qi); ++s) {
        int i = s * (nwarps * qi) + ty * qi + tx / blocks_per_tile_x_row;
        if (need_check) i = min(i, i_max);
        x_dmf[i * (WARP_SIZE_GGUF / qi) + i / qi + kbxd] =
            __half2float((bx + i * blocks_per_row_x + kbxd)->d);
      }
    } else {
#pragma unroll
      for (int s = 0; s < mmq_y / (nwarps * qi); ++s) {
        int i = s * (nwarps * qi) + ty * qi + tx / blocks_per_tile_x_row;
        x_dmf[i * (WARP_SIZE_GGUF / qi) + i / qi + kbxd] = 0.0f;
      }
    }
  };

  for (int c = 0; c < len; ++c) {
    const int y = y0 + c;
    const int e = expert_ids[y];
    if (e < 0) continue;
    if (e != cur_e) {
      if (cur_e >= 0) __syncthreads();  // previous dot loop done reading tile_x
      load_weights(e);
      cur_e = e;
    }
    const int col_dst = sorted_token_ids[y * mmq_x + ty];
    const int col_y_eff = col_dst / top_k;

    // activation tile: 8 tokens x 4 blocks, out-of-range slots zeroed.
    const int kb_ = tx / QI8_1;
    if (col_y_eff < ncols_y && kb_ < blocks_per_col_y) {
      const block_q8_1* by0 =
          &((const block_q8_1*)vy)[col_y_eff * blocks_per_col_y + kb_];
      tile_y_qs[ty * WARP_SIZE_GGUF + tx] =
          get_int_from_int8_aligned(by0->qs, tx % QI8_1);
      if (tx % QI8_1 == 0)
        y_dsf[ty * (WARP_SIZE_GGUF / QI8_1) + tx / QI8_1] = __low2float(by0->ds);
    } else {
      tile_y_qs[ty * WARP_SIZE_GGUF + tx] = 0;
      if (tx % QI8_1 == 0)
        y_dsf[ty * (WARP_SIZE_GGUF / QI8_1) + tx / QI8_1] = 0.0f;
    }
    __syncthreads();

    float sum[mmq_y / WARP_SIZE_GGUF] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < k_end; k += vdr) {
#pragma unroll
      for (int i = 0; i < mmq_y; i += WARP_SIZE_GGUF) {
        sum[i / WARP_SIZE_GGUF] +=
            vec_dot_q8_0_q8_1_mul_mat(tile_x_ql, tile_x_dm, tile_x_qh,
                                      tile_x_sc, tile_y_qs, tile_y_ds,
                                      tx + i, ty, k);
      }
    }
    __syncthreads();

    if (col_dst < ncols_dst) {
#pragma unroll
      for (int i = 0; i < mmq_y; i += WARP_SIZE_GGUF) {
        const int row_dst = row_dst_0 + tx + i;
        if (row_dst < nrows_dst)
          dst[(int64_t)col_dst * nrows_dst + row_dst] = sum[i / WARP_SIZE_GGUF];
      }
    }
  }
}

template <typename scalar_t>
static void ggml_moe_q8_0_q8_1_cuda(
    const void* inp, const void* w, scalar_t* dst, const int* sorted_token_ids,
    const int* expert_ids, const int* num_tokens_post_padded,
    const int exp_stride, const int ncols_x, const int nrows_x,
    const int ncols_y, const int nrows_y, const int nrows_dst, const int top_k,
    const int tokens_post_padded, cudaStream_t stream) {
  const int mmq_x = MOE_X_Q8_0;
  const int mmq_y = MOE_Y_Q8_0;
  const int nwarps = NWARPS_Q8_0;

  const int block_num_x = (nrows_x + mmq_y - 1) / mmq_y;
  const int block_num_y = (tokens_post_padded) / mmq_x;
  const dim3 block_nums(block_num_x, block_num_y, 1);
  const dim3 block_dims(WARP_SIZE_GGUF, nwarps, 1);

  static const bool two_phase = []() {
    const char* e = std::getenv("VLLM_GFX906_MOE_TWO_PHASE");
    return e != nullptr && e[0] != '\0' && e[0] != '0';
  }();
  // w2 expert loop: only when the whole K row fits one tile chunk (<= 4 Q8_0
  // blocks) and the caller selected token-block batching.  Unset or 0 keeps the
  // two-phase / legacy path byte-for-byte.  The loop also needs a prefill-sized
  // token count: ncols_y is the routed token-slot count (M*topk; topk=10 here),
  // so ncols_y >= 1280 is M >= 128.  At the batch-8 decode tier (80 routes) the
  // loop's grid collapses to ~5 y-blocks and is latency-bound (+34 us/layer at
  // M=8, measured), so decode tiers and small prefills keep the two-phase
  // kernel byte-for-byte.
  static const int w2_loop = []() {
    const char* e = std::getenv("VLLM_GFX906_MOE_W2_LOOP");
    return e == nullptr ? 0 : std::max(0, std::atoi(e));
  }();
  if (w2_loop > 0 && ncols_x <= 4 * QK8_0 && (ncols_x % QK8_0) == 0 &&
      ncols_y >= 1280) {
    const int w2_chunk = w2_loop >= 16 ? 16 : (w2_loop >= 8 ? 8 : 4);
    const dim3 w2_nums(block_num_x, (block_num_y + w2_chunk - 1) / w2_chunk, 1);
#define MOE_W2_LOOP_LAUNCH(NEED_CHECK, CH)                                    \
    moe_q8_0_expert_loop<scalar_t, NEED_CHECK, CH><<<w2_nums, block_dims, 0,   \
                                                     stream>>>(                \
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,     \
        block_num_y, exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, \
        top_k)
    if (nrows_x % mmq_y == 0) {
      if (w2_chunk == 16) { MOE_W2_LOOP_LAUNCH(false, 16); }
      else if (w2_chunk == 8) { MOE_W2_LOOP_LAUNCH(false, 8); }
      else { MOE_W2_LOOP_LAUNCH(false, 4); }
    } else {
      if (w2_chunk == 16) { MOE_W2_LOOP_LAUNCH(true, 16); }
      else if (w2_chunk == 8) { MOE_W2_LOOP_LAUNCH(true, 8); }
      else { MOE_W2_LOOP_LAUNCH(true, 4); }
    }
#undef MOE_W2_LOOP_LAUNCH
    return;
  }
  if (nrows_x % mmq_y == 0) {
    constexpr bool need_check = false;
    if (two_phase) {
      moe_q8_0_twophase<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
          w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
          exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
    } else {
      moe_q8_0<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
          w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
          exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
    }
  } else {
    constexpr bool need_check = true;
    if (two_phase) {
      moe_q8_0_twophase<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
          w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
          exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
    } else {
      moe_q8_0<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
          w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
          exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
    }
  }
}

#if defined(USE_ROCM)
  #define MOE_X_Q2_K 8
  #define MOE_Y_Q2_K 128
  #define NWARPS_Q2_K 8
#else
  #define MOE_X_Q2_K 4
  #define MOE_Y_Q2_K 32
  #define NWARPS_Q2_K 4
#endif

template <typename scalar_t, bool need_check>
static __global__ void
#if defined(USE_ROCM)
__launch_bounds__(WARP_SIZE_GGUF* NWARPS_Q2_K, 2)
#endif
    moe_q2_K(const void* __restrict__ vx, const void* __restrict__ vy,
             scalar_t* __restrict__ dst, const int* sorted_token_ids,
             const int* expert_ids, const int* num_tokens_post_padded,
             const int exp_stride, const int ncols_x, const int nrows_x,
             const int ncols_y, const int nrows_y, const int nrows_dst,
             const int top_k) {
  const int mmq_x = MOE_X_Q2_K;
  const int mmq_y = MOE_Y_Q2_K;
  const int nwarps = NWARPS_Q2_K;

  moe_q<scalar_t, QK_K, QR2_K, QI2_K, false, block_q2_K, mmq_x, mmq_y, nwarps,
        allocate_tiles_q2_K<mmq_y>, load_tiles_q2_K<mmq_y, nwarps, need_check>,
        VDR_Q2_K_Q8_1_MMQ, vec_dot_q2_K_q8_1_mul_mat>(
      vx, vy, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
      exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
}

template <typename scalar_t>
static void ggml_moe_q2_K_q8_1_cuda(
    const void* inp, const void* w, scalar_t* dst, const int* sorted_token_ids,
    const int* expert_ids, const int* num_tokens_post_padded,
    const int exp_stride, const int ncols_x, const int nrows_x,
    const int ncols_y, const int nrows_y, const int nrows_dst, const int top_k,
    const int tokens_post_padded, cudaStream_t stream) {
  const int mmq_x = MOE_X_Q2_K;
  const int mmq_y = MOE_Y_Q2_K;
  const int nwarps = NWARPS_Q2_K;

  const int block_num_x = (nrows_x + mmq_y - 1) / mmq_y;
  const int block_num_y = (tokens_post_padded) / mmq_x;
  const dim3 block_nums(block_num_x, block_num_y, 1);
  const dim3 block_dims(WARP_SIZE_GGUF, nwarps, 1);

  if (nrows_x % mmq_y == 0) {
    constexpr bool need_check = false;
    moe_q2_K<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  } else {
    constexpr bool need_check = true;
    moe_q2_K<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  }
}

// Q2_0 (GGML type 42): 64-weight blocks with one f16 scale. Same tile shape
// as the other flat quants; the dot product carries the (code-1) offset.
#if defined(USE_ROCM)
  #define MOE_X_Q2_0 8
  #define MOE_Y_Q2_0 128
  #define NWARPS_Q2_0 8
#else
  #define MOE_X_Q2_0 4
  #define MOE_Y_Q2_0 32
  #define NWARPS_Q2_0 4
#endif

template <typename scalar_t, bool need_check>
static __global__ void
#if defined(USE_ROCM)
__launch_bounds__(WARP_SIZE_GGUF* NWARPS_Q2_0, 2)
#endif
    moe_q2_0(const void* __restrict__ vx, const void* __restrict__ vy,
             scalar_t* __restrict__ dst, const int* __restrict__ sorted_token_ids,
             const int* __restrict__ expert_ids,
             const int* __restrict__ num_tokens_post_padded,
             const int exp_stride, const int ncols_x, const int nrows_x,
             const int ncols_y, const int nrows_y, const int nrows_dst,
             const int top_k) {
  const int mmq_x = MOE_X_Q2_0;
  const int mmq_y = MOE_Y_Q2_0;
  const int nwarps = NWARPS_Q2_0;

  moe_q<scalar_t, QK2_0, QR2_0, QI2_0_MMQ, false, block_q2_0, mmq_x, mmq_y,
        nwarps, allocate_tiles_q2_0<mmq_y>,
        load_tiles_q2_0<mmq_y, nwarps, need_check>, VDR_Q2_0_Q8_1_MMQ,
        vec_dot_q2_0_q8_1_mul_mat>(
      vx, vy, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
      exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
}

template <typename scalar_t>
static void ggml_moe_q2_0_q8_1_cuda(
    const void* inp, const void* w, scalar_t* dst, const int* sorted_token_ids,
    const int* expert_ids, const int* num_tokens_post_padded,
    const int exp_stride, const int ncols_x, const int nrows_x,
    const int ncols_y, const int nrows_y, const int nrows_dst, const int top_k,
    const int tokens_post_padded, cudaStream_t stream) {
  const int mmq_x = MOE_X_Q2_0;
  const int mmq_y = MOE_Y_Q2_0;
  const int nwarps = NWARPS_Q2_0;

  const int block_num_x = (nrows_x + mmq_y - 1) / mmq_y;
  const int block_num_y = (tokens_post_padded) / mmq_x;
  const dim3 block_nums(block_num_x, block_num_y, 1);
  const dim3 block_dims(WARP_SIZE_GGUF, nwarps, 1);

  if (nrows_x % mmq_y == 0) {
    constexpr bool need_check = false;
    moe_q2_0<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  } else {
    constexpr bool need_check = true;
    moe_q2_0<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  }
}

#if defined(USE_ROCM)
  #define MOE_X_Q3_K 8
  #define MOE_Y_Q3_K 128
  #define NWARPS_Q3_K 8
#else
  #define MOE_X_Q3_K 4
  #define MOE_Y_Q3_K 32
  #define NWARPS_Q3_K 4
#endif

template <typename scalar_t, bool need_check>
static __global__ void
#if defined(USE_ROCM)
__launch_bounds__(WARP_SIZE_GGUF* NWARPS_Q3_K, 2)
#endif
    moe_q3_K(const void* __restrict__ vx, const void* __restrict__ vy,
             scalar_t* __restrict__ dst, const int* sorted_token_ids,
             const int* expert_ids, const int* num_tokens_post_padded,
             const int exp_stride, const int ncols_x, const int nrows_x,
             const int ncols_y, const int nrows_y, const int nrows_dst,
             const int top_k) {

  const int mmq_x = MOE_X_Q3_K;
  const int mmq_y = MOE_Y_Q3_K;
  const int nwarps = NWARPS_Q3_K;

  moe_q<scalar_t, QK_K, QR3_K, QI3_K, false, block_q3_K, mmq_x, mmq_y, nwarps,
        allocate_tiles_q3_K<mmq_y>, load_tiles_q3_K<mmq_y, nwarps, need_check>,
        VDR_Q3_K_Q8_1_MMQ, vec_dot_q3_K_q8_1_mul_mat>(
      vx, vy, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
      exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
}
template <typename scalar_t>
static void ggml_moe_q3_K_q8_1_cuda(
    const void* inp, const void* w, scalar_t* dst, const int* sorted_token_ids,
    const int* expert_ids, const int* num_tokens_post_padded,
    const int exp_stride, const int ncols_x, const int nrows_x,
    const int ncols_y, const int nrows_y, const int nrows_dst, const int top_k,
    const int tokens_post_padded, cudaStream_t stream) {
  const int mmq_x = MOE_X_Q3_K;
  const int mmq_y = MOE_Y_Q3_K;
  const int nwarps = NWARPS_Q3_K;

  const int block_num_x = (nrows_x + mmq_y - 1) / mmq_y;
  const int block_num_y = (tokens_post_padded) / mmq_x;
  const dim3 block_nums(block_num_x, block_num_y, 1);
  const dim3 block_dims(WARP_SIZE_GGUF, nwarps, 1);

  if (nrows_x % mmq_y == 0) {
    constexpr bool need_check = false;
    moe_q3_K<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  } else {
    constexpr bool need_check = true;
    moe_q3_K<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  }
}

#if defined(USE_ROCM)
  #define MOE_X_Q4_K 8
  #define MOE_Y_Q4_K 128
  #define NWARPS_Q4_K 8
#else
  #define MOE_X_Q4_K 4
  #define MOE_Y_Q4_K 32
  #define NWARPS_Q4_K 4
#endif

template <typename scalar_t, bool need_check>
static __global__ void
#if defined(USE_ROCM)
__launch_bounds__(WARP_SIZE_GGUF* NWARPS_Q4_K, 2)
#endif
    moe_q4_K(const void* __restrict__ vx, const void* __restrict__ vy,
             scalar_t* __restrict__ dst, const int* sorted_token_ids,
             const int* expert_ids, const int* num_tokens_post_padded,
             const int exp_stride, const int ncols_x, const int nrows_x,
             const int ncols_y, const int nrows_y, const int nrows_dst,
             const int top_k) {
  const int mmq_x = MOE_X_Q4_K;
  const int mmq_y = MOE_Y_Q4_K;
  const int nwarps = NWARPS_Q4_K;

  moe_q<scalar_t, QK_K, QR4_K, QI4_K, true, block_q4_K, mmq_x, mmq_y, nwarps,
        allocate_tiles_q4_K<mmq_y>, load_tiles_q4_K<mmq_y, nwarps, need_check>,
        VDR_Q4_K_Q8_1_MMQ, vec_dot_q4_K_q8_1_mul_mat>(
      vx, vy, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
      exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
}

template <typename scalar_t>
static void ggml_moe_q4_K_q8_1_cuda(
    const void* inp, const void* w, scalar_t* dst, const int* sorted_token_ids,
    const int* expert_ids, const int* num_tokens_post_padded,
    const int exp_stride, const int ncols_x, const int nrows_x,
    const int ncols_y, const int nrows_y, const int nrows_dst, const int top_k,
    const int tokens_post_padded, cudaStream_t stream) {
  const int mmq_x = MOE_X_Q4_K;
  const int mmq_y = MOE_Y_Q4_K;
  const int nwarps = NWARPS_Q4_K;

  const int block_num_x = (nrows_x + mmq_y - 1) / mmq_y;
  const int block_num_y = (tokens_post_padded) / mmq_x;
  const dim3 block_nums(block_num_x, block_num_y, 1);
  const dim3 block_dims(WARP_SIZE_GGUF, nwarps, 1);

  if (nrows_x % mmq_y == 0) {
    constexpr bool need_check = false;
    moe_q4_K<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  } else {
    constexpr bool need_check = true;
    moe_q4_K<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  }
}

#if defined(USE_ROCM)
  #define MOE_X_Q5_K 8
  #define MOE_Y_Q5_K 128
  #define NWARPS_Q5_K 8
#else
  #define MOE_X_Q5_K 4
  #define MOE_Y_Q5_K 32
  #define NWARPS_Q5_K 4
#endif

template <typename scalar_t, bool need_check>
static __global__ void
#if defined(USE_ROCM)
__launch_bounds__(WARP_SIZE_GGUF* NWARPS_Q5_K, 2)
#endif
    moe_q5_K(const void* __restrict__ vx, const void* __restrict__ vy,
             scalar_t* __restrict__ dst, const int* sorted_token_ids,
             const int* expert_ids, const int* num_tokens_post_padded,
             const int exp_stride, const int ncols_x, const int nrows_x,
             const int ncols_y, const int nrows_y, const int nrows_dst,
             const int top_k) {
  const int mmq_x = MOE_X_Q5_K;
  const int mmq_y = MOE_Y_Q5_K;
  const int nwarps = NWARPS_Q5_K;

  moe_q<scalar_t, QK_K, QR5_K, QI5_K, true, block_q5_K, mmq_x, mmq_y, nwarps,
        allocate_tiles_q5_K<mmq_y>, load_tiles_q5_K<mmq_y, nwarps, need_check>,
        VDR_Q5_K_Q8_1_MMQ, vec_dot_q5_K_q8_1_mul_mat>(
      vx, vy, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
      exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
}

template <typename scalar_t>
static void ggml_moe_q5_K_q8_1_cuda(
    const void* inp, const void* w, scalar_t* dst, const int* sorted_token_ids,
    const int* expert_ids, const int* num_tokens_post_padded,
    const int exp_stride, const int ncols_x, const int nrows_x,
    const int ncols_y, const int nrows_y, const int nrows_dst, const int top_k,
    const int tokens_post_padded, cudaStream_t stream) {
  const int mmq_x = MOE_X_Q5_K;
  const int mmq_y = MOE_Y_Q5_K;
  const int nwarps = NWARPS_Q5_K;

  const int block_num_x = (nrows_x + mmq_y - 1) / mmq_y;
  const int block_num_y = (tokens_post_padded) / mmq_x;
  const dim3 block_nums(block_num_x, block_num_y, 1);
  const dim3 block_dims(WARP_SIZE_GGUF, nwarps, 1);

  if (nrows_x % mmq_y == 0) {
    constexpr bool need_check = false;
    moe_q5_K<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  } else {
    constexpr bool need_check = true;
    moe_q5_K<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  }
}

#if defined(USE_ROCM)
  #define MOE_X_Q6_K 8
  #define MOE_Y_Q6_K 128
  #define NWARPS_Q6_K 8
#else
  #define MOE_X_Q6_K 4
  #define MOE_Y_Q6_K 32
  #define NWARPS_Q6_K 4
#endif

template <typename scalar_t, bool need_check>
static __global__ void
#if defined(USE_ROCM)
__launch_bounds__(WARP_SIZE_GGUF* NWARPS_Q6_K, 2)
#endif
    moe_q6_K(const void* __restrict__ vx, const void* __restrict__ vy,
             scalar_t* __restrict__ dst, const int* sorted_token_ids,
             const int* expert_ids, const int* num_tokens_post_padded,
             const int exp_stride, const int ncols_x, const int nrows_x,
             const int ncols_y, const int nrows_y, const int nrows_dst,
             const int top_k) {
  const int mmq_x = MOE_X_Q6_K;
  const int mmq_y = MOE_Y_Q6_K;
  const int nwarps = NWARPS_Q6_K;

  moe_q<scalar_t, QK_K, QR6_K, QI6_K, false, block_q6_K, mmq_x, mmq_y, nwarps,
        allocate_tiles_q6_K<mmq_y>, load_tiles_q6_K<mmq_y, nwarps, need_check>,
        VDR_Q6_K_Q8_1_MMQ, vec_dot_q6_K_q8_1_mul_mat>(
      vx, vy, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
      exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
}

template <typename scalar_t>
static void ggml_moe_q6_K_q8_1_cuda(
    const void* inp, const void* w, scalar_t* dst, const int* sorted_token_ids,
    const int* expert_ids, const int* num_tokens_post_padded,
    const int exp_stride, const int ncols_x, const int nrows_x,
    const int ncols_y, const int nrows_y, const int nrows_dst, const int top_k,
    const int tokens_post_padded, cudaStream_t stream) {
  const int mmq_x = MOE_X_Q6_K;
  const int mmq_y = MOE_Y_Q6_K;
  const int nwarps = NWARPS_Q6_K;

  const int block_num_x = (nrows_x + mmq_y - 1) / mmq_y;
  const int block_num_y = (tokens_post_padded) / mmq_x;
  const dim3 block_nums(block_num_x, block_num_y, 1);
  const dim3 block_dims(WARP_SIZE_GGUF, nwarps, 1);

  if (nrows_x % mmq_y == 0) {
    constexpr bool need_check = false;
    moe_q6_K<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  } else {
    constexpr bool need_check = true;
    moe_q6_K<scalar_t, need_check><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  }
}

// IQ2_XS/IQ3_S/IQ4_NL use the normalized 256-weight i-quant tile loaders from
// mmq.cuh.  Keeping the same expert/token grouping as the K-quant kernels
// avoids the one-warp-per-token MMVQ fallback during long prefill batches.
#if defined(USE_ROCM)
  #define MOE_X_IQ 8
  #define MOE_Y_IQ 128
  #define NWARPS_IQ 8
#else
  #define MOE_X_IQ 4
  #define MOE_Y_IQ 32
  #define NWARPS_IQ 4
#endif

template <typename scalar_t, bool need_check, int TILE_ROWS = MOE_Y_IQ>
static __global__ void
#if defined(USE_ROCM)
__launch_bounds__(WARP_SIZE_GGUF * NWARPS_IQ, 2)
#endif
    moe_iq4_nl(const void* __restrict__ vx, const void* __restrict__ vy,
               scalar_t* __restrict__ dst, const int* sorted_token_ids,
               const int* expert_ids, const int* num_tokens_post_padded,
               const int exp_stride, const int ncols_x, const int nrows_x,
               const int ncols_y, const int nrows_y, const int nrows_dst,
               const int top_k) {
  moe_q<scalar_t, QK_K, QR4_XS, QI4_XS, false, block_iq4_nl,
        MOE_X_IQ, TILE_ROWS, NWARPS_IQ,
        allocate_tiles_iq<TILE_ROWS, 2 * WARP_SIZE_GGUF + 1, 8>,
        load_tiles_moe_iq4_nl<TILE_ROWS, NWARPS_IQ, need_check>,
        VDR_IQ_Q8_1_MMQ, vec_dot_iq_v4_mul_mat, QK4_NL>(
      vx, vy, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
      exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
}

template <typename scalar_t>
static void ggml_moe_iq4_nl_q8_1_cuda(
    const void* inp, const void* w, scalar_t* dst,
    const int* sorted_token_ids, const int* expert_ids,
    const int* num_tokens_post_padded, const int exp_stride,
    const int ncols_x, const int nrows_x, const int ncols_y,
    const int nrows_y, const int nrows_dst, const int top_k,
    const int tokens_post_padded, cudaStream_t stream) {
  const char* tile_env = std::getenv("VLLM_GGUF_MOE_IQ4_NL_TILE_ROWS");
  int default_tile_rows = MOE_Y_IQ;
#ifdef USE_ROCM
  if (std::string(at::cuda::getCurrentDeviceProperties()->gcnArchName)
          .find("gfx906") == 0) {
    default_tile_rows = 32;
  }
#endif
  const int tile_rows = tile_env == nullptr ? default_tile_rows : std::atoi(tile_env);
  const dim3 block_dims(WARP_SIZE_GGUF, NWARPS_IQ, 1);
#define LAUNCH_IQ_TILE(ROWS_) \
  do { \
    const dim3 grid((nrows_x + ROWS_ - 1) / ROWS_, \
                    tokens_post_padded / MOE_X_IQ, 1); \
    if (nrows_x % ROWS_ == 0) { \
      moe_iq4_nl<scalar_t, false, ROWS_><<<grid, block_dims, 0, stream>>>( \
          w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded, \
          exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k); \
    } else { \
      moe_iq4_nl<scalar_t, true, ROWS_><<<grid, block_dims, 0, stream>>>( \
          w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded, \
          exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k); \
    } \
  } while (0)
  if (tile_rows == 32) {
    LAUNCH_IQ_TILE(32);
  } else if (tile_rows == 64) {
    LAUNCH_IQ_TILE(64);
  } else {
    LAUNCH_IQ_TILE(MOE_Y_IQ);
  }
#undef LAUNCH_IQ_TILE
}

template <typename scalar_t, bool need_check, int TILE_ROWS = MOE_Y_IQ>
static __global__ void
#if defined(USE_ROCM)
__launch_bounds__(WARP_SIZE_GGUF * NWARPS_IQ, 2)
#endif
    moe_iq3_s(const void* __restrict__ vx, const void* __restrict__ vy,
              scalar_t* __restrict__ dst, const int* sorted_token_ids,
              const int* expert_ids, const int* num_tokens_post_padded,
              const int exp_stride, const int ncols_x, const int nrows_x,
              const int ncols_y, const int nrows_y, const int nrows_dst,
              const int top_k) {
  moe_q<scalar_t, QK_K, QR4_XS, QI4_XS, false, block_iq3_s,
        MOE_X_IQ, TILE_ROWS, NWARPS_IQ,
        allocate_tiles_iq<TILE_ROWS, 2 * WARP_SIZE_GGUF + 1, 8>,
        load_tiles_iq3_s<TILE_ROWS, NWARPS_IQ, need_check>,
        VDR_IQ_Q8_1_MMQ, vec_dot_iq_v4_mul_mat>(
      vx, vy, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
      exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
}

template <typename scalar_t>
static void ggml_moe_iq3_s_q8_1_cuda(
    const void* inp, const void* w, scalar_t* dst,
    const int* sorted_token_ids, const int* expert_ids,
    const int* num_tokens_post_padded, const int exp_stride,
    const int ncols_x, const int nrows_x, const int ncols_y,
    const int nrows_y, const int nrows_dst, const int top_k,
    const int tokens_post_padded, cudaStream_t stream) {
  const char* tile_env = std::getenv("VLLM_GGUF_MOE_IQ3_S_TILE_ROWS");
  int default_tile_rows = MOE_Y_IQ;
#ifdef USE_ROCM
  if (std::string(at::cuda::getCurrentDeviceProperties()->gcnArchName)
          .find("gfx906") == 0) {
    default_tile_rows = 32;
  }
#endif
  const int tile_rows = tile_env == nullptr ? default_tile_rows : std::atoi(tile_env);
  const dim3 block_dims(WARP_SIZE_GGUF, NWARPS_IQ, 1);
#define LAUNCH_IQ_TILE(ROWS_) \
  do { \
    const dim3 grid((nrows_x + ROWS_ - 1) / ROWS_, \
                    tokens_post_padded / MOE_X_IQ, 1); \
    if (nrows_x % ROWS_ == 0) { \
      moe_iq3_s<scalar_t, false, ROWS_><<<grid, block_dims, 0, stream>>>( \
          w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded, \
          exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k); \
    } else { \
      moe_iq3_s<scalar_t, true, ROWS_><<<grid, block_dims, 0, stream>>>( \
          w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded, \
          exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k); \
    } \
  } while (0)
  if (tile_rows == 32) {
    LAUNCH_IQ_TILE(32);
  } else if (tile_rows == 64) {
    LAUNCH_IQ_TILE(64);
  } else {
    LAUNCH_IQ_TILE(MOE_Y_IQ);
  }
#undef LAUNCH_IQ_TILE
}

template <typename scalar_t, bool need_check>
static __global__ void
#if defined(USE_ROCM)
__launch_bounds__(WARP_SIZE_GGUF * NWARPS_IQ, 2)
#endif
    moe_iq2_xs(const void* __restrict__ vx, const void* __restrict__ vy,
               scalar_t* __restrict__ dst, const int* sorted_token_ids,
               const int* expert_ids, const int* num_tokens_post_padded,
               const int exp_stride, const int ncols_x, const int nrows_x,
               const int ncols_y, const int nrows_y, const int nrows_dst,
               const int top_k) {
  moe_q<scalar_t, QK_K, QR4_XS, QI4_XS, false, block_iq2_xs,
        MOE_X_IQ, MOE_Y_IQ, NWARPS_IQ,
        allocate_tiles_iq<MOE_Y_IQ, 2 * WARP_SIZE_GGUF + 1, 16>,
        load_tiles_iq2_xs<MOE_Y_IQ, NWARPS_IQ, need_check>,
        VDR_IQ_Q8_1_MMQ, vec_dot_iq_v8_mul_mat>(
      vx, vy, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
      exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
}

template <typename scalar_t>
static void ggml_moe_iq2_xs_q8_1_cuda(
    const void* inp, const void* w, scalar_t* dst,
    const int* sorted_token_ids, const int* expert_ids,
    const int* num_tokens_post_padded, const int exp_stride,
    const int ncols_x, const int nrows_x, const int ncols_y,
    const int nrows_y, const int nrows_dst, const int top_k,
    const int tokens_post_padded, cudaStream_t stream) {
  const dim3 block_nums((nrows_x + MOE_Y_IQ - 1) / MOE_Y_IQ,
                        tokens_post_padded / MOE_X_IQ, 1);
  const dim3 block_dims(WARP_SIZE_GGUF, NWARPS_IQ, 1);
  if (nrows_x % MOE_Y_IQ == 0) {
    moe_iq2_xs<scalar_t, false><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  } else {
    moe_iq2_xs<scalar_t, true><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  }
}

// The remaining normalized i-quant families (IQ3_XXS v4, IQ2_S v8 and the
// IQ4_XS tile pair) use the same expert/token grouping so long prefill
// batches avoid the per-token MMVQ fallback on them too.
template <typename scalar_t, bool need_check, int TILE_ROWS = MOE_Y_IQ>
static __global__ void
#if defined(USE_ROCM)
__launch_bounds__(WARP_SIZE_GGUF * NWARPS_IQ, 2)
#endif
    moe_iq3_xxs(const void* __restrict__ vx, const void* __restrict__ vy,
                scalar_t* __restrict__ dst, const int* sorted_token_ids,
                const int* expert_ids, const int* num_tokens_post_padded,
                const int exp_stride, const int ncols_x, const int nrows_x,
                const int ncols_y, const int nrows_y, const int nrows_dst,
                const int top_k) {
  moe_q<scalar_t, QK_K, QR4_XS, QI4_XS, false, block_iq3_xxs,
        MOE_X_IQ, TILE_ROWS, NWARPS_IQ,
        allocate_tiles_iq<TILE_ROWS, 2 * WARP_SIZE_GGUF + 1, 8>,
        load_tiles_iq3_xxs<TILE_ROWS, NWARPS_IQ, need_check>,
        VDR_IQ_Q8_1_MMQ, vec_dot_iq_v4_mul_mat>(
      vx, vy, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
      exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
}

template <typename scalar_t>
static void ggml_moe_iq3_xxs_q8_1_cuda(
    const void* inp, const void* w, scalar_t* dst,
    const int* sorted_token_ids, const int* expert_ids,
    const int* num_tokens_post_padded, const int exp_stride,
    const int ncols_x, const int nrows_x, const int ncols_y, const int nrows_y,
    const int nrows_dst, const int top_k,
    const int tokens_post_padded, cudaStream_t stream) {
  const char* tile_env = std::getenv("VLLM_GGUF_MOE_IQ3_XXS_TILE_ROWS");
  int default_tile_rows = MOE_Y_IQ;
#ifdef USE_ROCM
  if (std::string(at::cuda::getCurrentDeviceProperties()->gcnArchName)
          .find("gfx906") == 0) {
    default_tile_rows = 32;
  }
#endif
  const int tile_rows = tile_env == nullptr ? default_tile_rows : std::atoi(tile_env);
  const dim3 block_dims(WARP_SIZE_GGUF, NWARPS_IQ, 1);
#define LAUNCH_IQ_TILE(ROWS_) \
  do { \
    const dim3 grid((nrows_x + ROWS_ - 1) / ROWS_, \
                    tokens_post_padded / MOE_X_IQ, 1); \
    if (nrows_x % ROWS_ == 0) { \
      moe_iq3_xxs<scalar_t, false, ROWS_><<<grid, block_dims, 0, stream>>>( \
          w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded, \
          exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k); \
    } else { \
      moe_iq3_xxs<scalar_t, true, ROWS_><<<grid, block_dims, 0, stream>>>( \
          w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded, \
          exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k); \
    } \
  } while (0)
  if (tile_rows == 32) {
    LAUNCH_IQ_TILE(32);
  } else if (tile_rows == 64) {
    LAUNCH_IQ_TILE(64);
  } else {
    LAUNCH_IQ_TILE(MOE_Y_IQ);
  }
#undef LAUNCH_IQ_TILE
}

template <typename scalar_t, bool need_check, int TILE_ROWS = MOE_Y_IQ>
static __global__ void
#if defined(USE_ROCM)
__launch_bounds__(WARP_SIZE_GGUF * NWARPS_IQ, 2)
#endif
    moe_iq2_s(const void* __restrict__ vx, const void* __restrict__ vy,
              scalar_t* __restrict__ dst, const int* sorted_token_ids,
              const int* expert_ids, const int* num_tokens_post_padded,
              const int exp_stride, const int ncols_x, const int nrows_x,
              const int ncols_y, const int nrows_y, const int nrows_dst,
              const int top_k) {
  moe_q<scalar_t, QK_K, QR4_XS, QI4_XS, false, block_iq2_s,
        MOE_X_IQ, TILE_ROWS, NWARPS_IQ,
        allocate_tiles_iq<TILE_ROWS, 2 * WARP_SIZE_GGUF + 1, 16>,
        load_tiles_iq2_s<TILE_ROWS, NWARPS_IQ, need_check>,
        VDR_IQ_Q8_1_MMQ, vec_dot_iq_v8_mul_mat>(
      vx, vy, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
      exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
}

template <typename scalar_t>
static void ggml_moe_iq2_s_q8_1_cuda(
    const void* inp, const void* w, scalar_t* dst,
    const int* sorted_token_ids, const int* expert_ids,
    const int* num_tokens_post_padded, const int exp_stride,
    const int ncols_x, const int nrows_x, const int ncols_y, const int nrows_y,
    const int nrows_dst, const int top_k,
    const int tokens_post_padded, cudaStream_t stream) {
  const char* tile_env = std::getenv("VLLM_GGUF_MOE_IQ2_S_TILE_ROWS");
  int default_tile_rows = MOE_Y_IQ;
#ifdef USE_ROCM
  if (std::string(at::cuda::getCurrentDeviceProperties()->gcnArchName)
          .find("gfx906") == 0) {
    default_tile_rows = 32;
  }
#endif
  const int tile_rows = tile_env == nullptr ? default_tile_rows : std::atoi(tile_env);
  const dim3 block_dims(WARP_SIZE_GGUF, NWARPS_IQ, 1);
#define LAUNCH_IQ_TILE(ROWS_) \
  do { \
    const dim3 grid((nrows_x + ROWS_ - 1) / ROWS_, \
                    tokens_post_padded / MOE_X_IQ, 1); \
    if (nrows_x % ROWS_ == 0) { \
      moe_iq2_s<scalar_t, false, ROWS_><<<grid, block_dims, 0, stream>>>( \
          w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded, \
          exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k); \
    } else { \
      moe_iq2_s<scalar_t, true, ROWS_><<<grid, block_dims, 0, stream>>>( \
          w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded, \
          exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k); \
    } \
  } while (0)
  if (tile_rows == 32) {
    LAUNCH_IQ_TILE(32);
  } else if (tile_rows == 64) {
    LAUNCH_IQ_TILE(64);
  } else {
    LAUNCH_IQ_TILE(MOE_Y_IQ);
  }
#undef LAUNCH_IQ_TILE
}

template <typename scalar_t, bool need_check, int TILE_ROWS = MOE_Y_IQ>
static __global__ void
#if defined(USE_ROCM)
__launch_bounds__(WARP_SIZE_GGUF * NWARPS_IQ, 2)
#endif
    moe_iq4_xs(const void* __restrict__ vx, const void* __restrict__ vy,
               scalar_t* __restrict__ dst, const int* sorted_token_ids,
               const int* expert_ids, const int* num_tokens_post_padded,
               const int exp_stride, const int ncols_x, const int nrows_x,
               const int ncols_y, const int nrows_y, const int nrows_dst,
               const int top_k) {
  moe_q<scalar_t, QK_K, QR4_XS, QI4_XS, false, block_iq4_xs,
        MOE_X_IQ, TILE_ROWS, NWARPS_IQ,
        allocate_tiles_iq4_xs<TILE_ROWS>,
        load_tiles_iq4_xs<TILE_ROWS, NWARPS_IQ, need_check>,
        VDR_IQ4_XS_Q8_1_MMQ, vec_dot_iq4_xs_q8_1_mul_mat>(
      vx, vy, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
      exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
}

template <typename scalar_t>
static void ggml_moe_iq4_xs_q8_1_cuda(
    const void* inp, const void* w, scalar_t* dst,
    const int* sorted_token_ids, const int* expert_ids,
    const int* num_tokens_post_padded, const int exp_stride,
    const int ncols_x, const int nrows_x, const int ncols_y,
    const int nrows_y, const int nrows_dst, const int top_k,
    const int tokens_post_padded, cudaStream_t stream) {
  const dim3 block_nums((nrows_x + MOE_Y_IQ - 1) / MOE_Y_IQ,
                        tokens_post_padded / MOE_X_IQ, 1);
  const dim3 block_dims(WARP_SIZE_GGUF, NWARPS_IQ, 1);
  if (nrows_x % MOE_Y_IQ == 0) {
    moe_iq4_xs<scalar_t, false><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  } else {
    moe_iq4_xs<scalar_t, true><<<block_nums, block_dims, 0, stream>>>(
        w, inp, dst, sorted_token_ids, expert_ids, num_tokens_post_padded,
        exp_stride, ncols_x, nrows_x, ncols_y, nrows_y, nrows_dst, top_k);
  }
}
