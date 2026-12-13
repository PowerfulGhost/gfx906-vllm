// gfx906 Q8_0 prefill GEMM on the two-plane repacked weight layout.
//
// One block computes 64 output rows x 128 tokens x 128 K-values (4 sub-blocks
// of 32) with 256 threads, a dp4a inner product and double-buffered LDS
// staging: 8 KiB of weight payload, 512 B of weight scales, 18 KiB of staged
// activations and 2.5 KiB of activation scales, so two blocks fit in a CU.
//
// The weight tile is read from the repacked layout (see
// vllm/.../gguf_q8_0_repack.py): a `qs` plane with one row per output row at
// `qs_stride` bytes, then an f16 scale plane holding (row, block) at
// `row * n_blocks + block`. De-aliasing the row stride is what makes a wide
// GEMM read the memory channels evenly; the separate scale plane is what lets
// the narrow mat-vec keep several rows per lane.
//
// Activations are the ordinary block_q8_1 rows that the tree's
// quantize_row_q8_1_cuda already produces, with `x_blocks` blocks per token.
#pragma once

// The including unit pulls in ggml-common.h (which has no include guard) and
// vecdotq.cuh first.

#define MMQ_RP_BM 64    // output rows per block
#define MMQ_RP_BN 128   // tokens per block
#define MMQ_RP_BK 4     // 32-value sub-blocks per K stage (= 128 values)
#define MMQ_RP_CW 64    // threads along the token axis
#define MMQ_RP_TN 2     // token columns per thread
#define MMQ_RP_NRL 4    // lanes along the row axis
#define MMQ_RP_NT (MMQ_RP_CW * MMQ_RP_NRL)
#define MMQ_RP_NROW (MMQ_RP_BM / MMQ_RP_NRL)

static_assert(MMQ_RP_CW * MMQ_RP_TN == MMQ_RP_BN, "token tile mismatch");

// One 32-value activation sub-block as the inner product consumes it: two
// uint4 (16 int8 each) plus the block scale widened to f32. `qs` is 4-byte
// aligned in a block_q8_1 (it follows the f16x2 header), so the payload is
// fetched as eight dwords rather than two uint4 loads.
struct mmq_rp_x_sub {
    uint4 q0, q1;
    float d;
};

struct mmq_rp_x_row {
    uint4 q[MMQ_RP_BK][2];
    uint4 pad;
};

static_assert(sizeof(mmq_rp_x_row) == (2 * MMQ_RP_BK + 1) * 16,
              "unexpected staged activation row size");

static __device__ __forceinline__ mmq_rp_x_sub mmq_rp_load_x(
        const block_q8_1 * __restrict__ y, const uint32_t col, const uint32_t sb,
        const uint32_t x_blocks) {
    const block_q8_1 & b = y[(size_t) col * x_blocks + sb];
    const int * q = reinterpret_cast<const int *>(b.qs);
    mmq_rp_x_sub out;
    out.q0 = make_uint4((uint32_t) q[0], (uint32_t) q[1], (uint32_t) q[2],
                        (uint32_t) q[3]);
    out.q1 = make_uint4((uint32_t) q[4], (uint32_t) q[5], (uint32_t) q[6],
                        (uint32_t) q[7]);
    out.d = __low2float(b.ds);
    return out;
}

// Rotate the 16 low lanes of each 32-lane half so the staged activation rows a
// warp reads in one instruction land in different LDS banks.
static __device__ __forceinline__ int mmq_rp_swz(const int lr) {
    const int n = lr >> 6;
    int tx = lr & 63;
    tx ^= (tx >> 5) << 4;
    return (n << 6) | tx;
}

template <typename scalar_t, bool row_on_x>
static __global__ void __launch_bounds__(MMQ_RP_NT, 2)
mul_mat_q8_0_repacked(const uint8_t * __restrict__ wbase,
                      const block_q8_1 * __restrict__ xq,
                      scalar_t * __restrict__ y,
                      const int ne0, const int ne1, const int n_tok,
                      const int x_blocks, const int qs_u4, const int dplane,
                      const int dst_s1) {
    const int t  = threadIdx.x + threadIdx.y * blockDim.x;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const uint32_t row0 = (row_on_x ? blockIdx.x : blockIdx.y) * MMQ_RP_BM;
    const uint32_t tok0 = (row_on_x ? blockIdx.y : blockIdx.x) * MMQ_RP_BN;
    const uint32_t n_sub = (uint32_t) ne0 >> 5;

    __shared__ uint4 sW_lo[MMQ_RP_BM][MMQ_RP_BK];
    __shared__ uint4 sW_hi[MMQ_RP_BM][MMQ_RP_BK];
    __shared__ uint16_t sWd[MMQ_RP_BK][MMQ_RP_BM];
    __shared__ mmq_rp_x_row sXq[MMQ_RP_BN];
    __shared__ float sXd[MMQ_RP_BN][MMQ_RP_BK + 1];

    float acc[MMQ_RP_NROW][MMQ_RP_TN] = {};

    constexpr int W_ELM = MMQ_RP_BM * MMQ_RP_BK;
    constexpr int X_ELM = MMQ_RP_BN * MMQ_RP_BK;
    constexpr int W_EPT = (W_ELM + MMQ_RP_NT - 1) / MMQ_RP_NT;
    constexpr int X_EPT = (X_ELM + MMQ_RP_NT - 1) / MMQ_RP_NT;

    const int sxc0 = mmq_rp_swz(tx);

    uint4  pw_lo[W_EPT];
    uint4  pw_hi[W_EPT];
    uint16_t pw_d[W_EPT];
    mmq_rp_x_sub px[X_EPT];

    // The whole 64 x 128 x 128 tile is in range: skip the per-element tests.
    const bool full_m = row0 + MMQ_RP_BM <= (uint32_t) ne1;
    const bool full_n = tok0 + MMQ_RP_BN <= (uint32_t) n_tok;
    const bool full_k = (n_sub & (MMQ_RP_BK - 1u)) == 0;
    const bool full_tile = full_m && full_n && full_k;

    auto load_w = [&](const uint32_t sb0, const bool checked) {
#pragma unroll
        for (int i = 0; i < W_EPT; i++) {
            const int e = t + i * MMQ_RP_NT;
            const int lr = e / MMQ_RP_BK;
            const int lk = e % MMQ_RP_BK;
            const uint32_t wrow = row0 + lr;
            const uint32_t sb = sb0 + lk;
            if (checked && (wrow >= (uint32_t) ne1 || sb >= n_sub)) {
                pw_lo[i] = make_uint4(0, 0, 0, 0);
                pw_hi[i] = make_uint4(0, 0, 0, 0);
                pw_d[i] = 0;
                continue;
            }
            const uint4 * qsp = reinterpret_cast<const uint4 *>(wbase);
            const size_t q4 = (size_t) wrow * qs_u4 + 2 * sb;
            pw_lo[i] = qsp[q4];
            pw_hi[i] = qsp[q4 + 1];
            pw_d[i] = reinterpret_cast<const uint16_t *>(wbase + dplane)
                [(size_t) wrow * n_sub + sb];
        }
    };

    auto load_x = [&](const uint32_t sb0, const bool checked) {
#pragma unroll
        for (int i = 0; i < X_EPT; i++) {
            const int e = t + i * MMQ_RP_NT;
            const int lr = e / MMQ_RP_BK;
            const int lk = e % MMQ_RP_BK;
            const uint32_t sb = sb0 + lk;
            const uint32_t xcol = tok0 + lr;
            if (checked && (xcol >= (uint32_t) n_tok || sb >= n_sub)) {
                // d == 0 kills the whole term; zero the payload as well so no
                // uninitialised register reaches the inner product.
                px[i].q0 = make_uint4(0, 0, 0, 0);
                px[i].q1 = make_uint4(0, 0, 0, 0);
                px[i].d = 0.0f;
                continue;
            }
            px[i] = mmq_rp_load_x(xq, xcol, sb, (uint32_t) x_blocks);
        }
    };

    auto store_stage = [&]() {
#pragma unroll
        for (int i = 0; i < W_EPT; i++) {
            const int e = t + i * MMQ_RP_NT;
            const int lr = e / MMQ_RP_BK;
            const int lk = e % MMQ_RP_BK;
            sW_lo[lr][lk] = pw_lo[i];
            sW_hi[lr][lk] = pw_hi[i];
            sWd[lk][lr] = pw_d[i];
        }
#pragma unroll
        for (int i = 0; i < X_EPT; i++) {
            const int e = t + i * MMQ_RP_NT;
            const int lr = e / MMQ_RP_BK;
            const int lk = e % MMQ_RP_BK;
            const int sXr = mmq_rp_swz(lr);
            sXq[sXr].q[lk][0] = px[i].q0;
            sXq[sXr].q[lk][1] = px[i].q1;
            sXd[sXr][lk] = px[i].d;
        }
    };

    auto compute_stage = [&]() {
        for (int kk = 0; kk < MMQ_RP_BK; kk++) {
            float dx[MMQ_RP_TN];
            int xq32[MMQ_RP_TN][8];
#pragma unroll
            for (int n = 0; n < MMQ_RP_TN; n++) {
                const int xcol = sxc0 + n * MMQ_RP_CW;
                const uint4 q0 = sXq[xcol].q[kk][0];
                const uint4 q1 = sXq[xcol].q[kk][1];
                dx[n] = sXd[xcol][kk];
                xq32[n][0] = (int) q0.x;
                xq32[n][1] = (int) q0.y;
                xq32[n][2] = (int) q0.z;
                xq32[n][3] = (int) q0.w;
                xq32[n][4] = (int) q1.x;
                xq32[n][5] = (int) q1.y;
                xq32[n][6] = (int) q1.z;
                xq32[n][7] = (int) q1.w;
            }
            const int row_base = ty * MMQ_RP_NROW;
            uint4 wlo = sW_lo[row_base][kk];
            uint4 whi = sW_hi[row_base][kk];
            const uint4 * dp16 = reinterpret_cast<const uint4 *>(&sWd[kk][row_base]);

#pragma unroll
            for (int g = 0; g < MMQ_RP_NROW; g += 8) {
                const uint4 dh4 = dp16[g / 8];
                const uint16_t * dh = reinterpret_cast<const uint16_t *>(&dh4);

#pragma unroll
                for (int rr = 0; rr < 8; rr++) {
                    const int r = g + rr;
                    const uint4 wlo_c = wlo, whi_c = whi;
                    if (r + 1 < MMQ_RP_NROW) {
                        wlo = sW_lo[row_base + r + 1][kk];
                        whi = sW_hi[row_base + r + 1][kk];
                    }
                    const float d = __half2float(
                        *reinterpret_cast<const __half *>(&dh[rr]));

#pragma unroll
                    for (int n = 0; n < MMQ_RP_TN; n++) {
                        int idot = 0;
                        idot = __dp4a((int) wlo_c.x, xq32[n][0], idot);
                        idot = __dp4a((int) whi_c.x, xq32[n][4], idot);
                        idot = __dp4a((int) wlo_c.y, xq32[n][1], idot);
                        idot = __dp4a((int) whi_c.y, xq32[n][5], idot);
                        idot = __dp4a((int) wlo_c.z, xq32[n][2], idot);
                        idot = __dp4a((int) whi_c.z, xq32[n][6], idot);
                        idot = __dp4a((int) wlo_c.w, xq32[n][3], idot);
                        idot = __dp4a((int) whi_c.w, xq32[n][7], idot);
                        acc[r][n] += d * dx[n] * (float) idot;
                    }
                }
            }
        }
    };

    if (full_tile) {
        load_w(0, false);
        load_x(0, false);
        for (uint32_t sb0 = 0; sb0 < n_sub; sb0 += MMQ_RP_BK) {
            store_stage();
            __syncthreads();
            if (sb0 + MMQ_RP_BK < n_sub) {
                load_w(sb0 + MMQ_RP_BK, false);
                load_x(sb0 + MMQ_RP_BK, false);
            }
            compute_stage();
            __syncthreads();
        }
    } else {
        load_w(0, true);
        load_x(0, true);
        for (uint32_t sb0 = 0; sb0 < n_sub; sb0 += MMQ_RP_BK) {
            store_stage();
            __syncthreads();
            if (sb0 + MMQ_RP_BK < n_sub) {
                load_w(sb0 + MMQ_RP_BK, true);
                load_x(sb0 + MMQ_RP_BK, true);
            }
            compute_stage();
            __syncthreads();
        }
    }

    // Epilogue. A lane owns NROW consecutive output rows of one token column, so
    // its stores are a contiguous run and neighbouring lanes are one output
    // element apart across token columns.
    const uint32_t rbase = row0 + ty * MMQ_RP_NROW;
    const int nvalid = min((int) ne1 - (int) rbase, MMQ_RP_NROW);
    if (nvalid <= 0) {
        return;
    }
#pragma unroll
    for (int n = 0; n < MMQ_RP_TN; n++) {
        const uint32_t tok = tok0 + tx + n * MMQ_RP_CW;
        if (tok >= (uint32_t) n_tok) {
            continue;
        }
        scalar_t * dst = y + (size_t) tok * dst_s1 + rbase;
        for (int r = 0; r < nvalid; r++) {
            dst[r] = acc[r][n];
        }
    }
}

template <typename scalar_t>
static void ggml_mul_mat_q8_0_repacked_cuda(
        const void * vx_w, const void * vy, scalar_t * dst, const int ne0,
        const int ne1, const int n_tok, const int x_blocks, const int qs_stride,
        const int dst_s1, const bool row_on_x, cudaStream_t stream) {
    const int ntile_row = (ne1 + MMQ_RP_BM - 1) / MMQ_RP_BM;
    const int ntile_tok = (n_tok + MMQ_RP_BN - 1) / MMQ_RP_BN;
    // Token tiles on blockIdx.x keep a weight row tile L2-resident across every
    // token tile that reuses it; row tiles on x is the canonical order.
    const dim3 grid(row_on_x ? ntile_row : ntile_tok,
                    row_on_x ? ntile_tok : ntile_row, 1);
    const dim3 block(MMQ_RP_CW, MMQ_RP_NRL, 1);
    if (row_on_x) {
        mul_mat_q8_0_repacked<scalar_t, true><<<grid, block, 0, stream>>>(
            (const uint8_t *) vx_w, (const block_q8_1 *) vy, dst, ne0, ne1,
            n_tok, x_blocks, qs_stride >> 4, ne1 * qs_stride, dst_s1);
    } else {
        mul_mat_q8_0_repacked<scalar_t, false><<<grid, block, 0, stream>>>(
            (const uint8_t *) vx_w, (const block_q8_1 *) vy, dst, ne0, ne1,
            n_tok, x_blocks, qs_stride >> 4, ne1 * qs_stride, dst_s1);
    }
}
