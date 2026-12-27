#pragma once

// Zero-dependency C++17 AVX2+FMA (+ optional F16C / OpenMP) Fused Neural Rollout Engine
// for Stella Tower Lab (`ConditionedJointGradNet`: v1 148/68, v2 160/76, RSI 160/80).
//
// Features:
//   1. Runtime CPUID detection (AVX2 + FMA + F16C + OS XSAVE) with automatic safe scalar FP32 fallback;
//   2. Full dynamic dimension support (cond_state_dim 148/160, cond_action_dim 68/76/80,
//      variable width, state_blocks, action_blocks, pure_root_dim, pure_action_dim);
//   3. Inline PublicProjector (roots + batched actions) & exact F20 tail_domain / tail_features / tail_action;
//   4. FP32 (exact <=1e-4 parity) and F16C (17 MB, 0.0000 regret) 6x16 register-blocked KC-tiled GEMM
//      with fused bias + SiLU + residual add;
//   5. Complete forward paths:
//      - forward_batch(..., rollout_only=true/false) -> q / scores, chosen, v_state, adv_delta, state_probs, action_probs
//      - predict_state_value_batch(...) -> v_state, state_probs (2.6x faster leaf eval)
//      - rollout_to_end_fused(...) -> pure in-C++ encode->nn->argmax->step loop with steady_clock deadline + EMA guard
//        and trivial 1-action fast skip (zero Python/ctypes crossing per rollout step).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <cpuid.h>
#endif

#if !defined(STELLA_NO_SIMD) && (defined(__AVX2__) || (defined(_MSC_VER) && defined(_M_X64)) || ((defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)))
#include <immintrin.h>
#define STELLA_HAS_AVX2_FMA 1
#define STELLA_HAS_F16C 1
#if defined(_MSC_VER)
#define STELLA_AVX2_FN __declspec(noinline)
#define STELLA_AVX2_INLINE __forceinline
#else
#define STELLA_AVX2_FN __attribute__((noinline, target("avx2,fma,f16c")))
#define STELLA_AVX2_INLINE inline __attribute__((always_inline, target("avx2,fma,f16c")))
#endif
#else
#define STELLA_HAS_AVX2_FMA 0
#define STELLA_HAS_F16C 0
#define STELLA_AVX2_FN
#define STELLA_AVX2_INLINE inline
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace stella_nn {

constexpr int32_t SIM_COND_STATE_DIM = 172;
constexpr int32_t SIM_COND_ACTION_DIM = 88;

// ============================================================================
// 1. Runtime CPUID Feature Detection (safe across older CPUs / MaaStellaSora)
// ============================================================================

struct CpuCaps {
    bool avx2 = false;
    bool fma = false;
    bool f16c = false;
};

inline CpuCaps detect_cpu_caps() {
    static const CpuCaps cached = []() -> CpuCaps {
        CpuCaps caps;
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
        int regs[4] = {0, 0, 0, 0};
        __cpuid(regs, 0);
        int max_leaf = regs[0];
        if (max_leaf >= 1) {
            __cpuid(regs, 1);
            bool osxsave = (regs[2] & (1 << 27)) != 0;
            bool avx = (regs[2] & (1 << 28)) != 0;
            bool fma = (regs[2] & (1 << 12)) != 0;
            bool f16c = (regs[2] & (1 << 29)) != 0;
            if (osxsave && avx) {
                uint64_t xcr0 = _xgetbv(0);
                bool ymm_enabled = ((xcr0 & 0x6ULL) == 0x6ULL);
                if (ymm_enabled) {
                    caps.fma = fma;
                    caps.f16c = f16c;
                    if (max_leaf >= 7) {
                        __cpuidex(regs, 7, 0);
                        caps.avx2 = (regs[1] & (1 << 5)) != 0;
                    }
                }
            }
        }
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (__get_cpuid(0, &eax, &ebx, &ecx, &edx) && eax >= 1) {
            __get_cpuid(1, &eax, &ebx, &ecx, &edx);
            bool osxsave = (ecx & (1u << 27)) != 0;
            bool avx = (ecx & (1u << 28)) != 0;
            bool fma = (ecx & (1u << 12)) != 0;
            bool f16c = (ecx & (1u << 29)) != 0;
            if (osxsave && avx) {
                unsigned int xlo = 0, xhi = 0;
                __asm__ __volatile__("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
                bool ymm_enabled = ((xlo & 0x6u) == 0x6u);
                if (ymm_enabled) {
                    caps.fma = fma;
                    caps.f16c = f16c;
                    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
                        caps.avx2 = (ebx & (1u << 5)) != 0;
                    }
                }
            }
        }
#endif
        return caps;
    }();
    return cached;
}

enum PrecisionMode : int32_t {
    PREC_FP32 = 0,
    PREC_F16C = 1,
    PREC_W8A32 = 2,
};

// ============================================================================
// 2. Model Config & Output Structures
// ============================================================================

struct StellaNNModelConfig {
    int32_t width = 384;
    int32_t state_blocks = 3;
    int32_t action_blocks = 2;
    int32_t pure_root_dim = 384;
    int32_t pure_action_dim = 128;
    int32_t cond_state_dim = 172;
    int32_t cond_action_dim = 88;
    int32_t tail_hidden_dim = 64;
    int32_t head_hidden_dim = 192;
    int32_t max_coins = 4000;
    float eff_scale = 2.0f;
    int32_t precision_mode = PREC_FP32;
    int32_t dual_stage_head = 0;
    int32_t stage_gate_dim = 64;
};

struct ForwardOutputView {
    // Rollout-only outputs (always filled when rollout_only=true; scores also filled when false)
    float* out_scores = nullptr;         // [total_A] (rollout_only: eff_scale*anchor_q + raw_delta; full: q_total)
    int32_t* out_chosen = nullptr;       // [B] menu-local argmax
    // Full-mode optional outputs (filled when rollout_only=false and pointer != nullptr)
    float* out_v_state = nullptr;        // [B]
    float* out_adv_delta = nullptr;      // [total_A]
    float* out_state_probs = nullptr;    // [B * 3]
    float* out_action_probs = nullptr;   // [total_A * 3]
};

struct RolloutSummaryC {
    int32_t steps_executed = 0;
    int32_t nn_forwards = 0;
    int32_t trivial_steps = 0;
    int32_t timed_out = 0;
    int32_t completed_envs = 0;
    double elapsed_ms = 0.0;
};

// ============================================================================
// 3. Portable Math & SIMD Helpers
// ============================================================================

inline float scalar_silu(float x) {
    if (x > 40.0f) return x;
    if (x < -40.0f) return 0.0f;
    return x / (1.0f + std::exp(-x));
}

inline float scalar_sigmoid(float x) {
    if (x > 40.0f) return 1.0f;
    if (x < -40.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

#if STELLA_HAS_AVX2_FMA
STELLA_AVX2_INLINE __m256 avx2_exp_ps(__m256 x) {
    const __m256 max_x = _mm256_set1_ps(88.3762626647949f);
    const __m256 min_x = _mm256_set1_ps(-88.3762626647949f);
    x = _mm256_max_ps(_mm256_min_ps(x, max_x), min_x);

    const __m256 log2ef = _mm256_set1_ps(1.44269504088896341f);
    const __m256 half = _mm256_set1_ps(0.5f);
    __m256 fx = _mm256_floor_ps(_mm256_fmadd_ps(x, log2ef, half));

    const __m256 c1 = _mm256_set1_ps(0.693359375f);
    const __m256 c2 = _mm256_set1_ps(-2.12194440e-4f);
    __m256 z = _mm256_fnmadd_ps(fx, c1, x);
    z = _mm256_fnmadd_ps(fx, c2, z);

    __m256 z2 = _mm256_mul_ps(z, z);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, z, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, z2, z);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));

    __m256i emm0 = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(emm0));
}

STELLA_AVX2_INLINE __m256 avx2_silu_ps(__m256 x) {
    __m256 neg_x = _mm256_xor_ps(x, _mm256_set1_ps(-0.0f));
    return _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0f), avx2_exp_ps(neg_x)));
}

STELLA_AVX2_INLINE float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

STELLA_AVX2_FN inline uint16_t float32_to_fp16_f16c(float v) {
    __m128 vf = _mm_set_ss(v);
    __m128i vh = _mm_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
    return static_cast<uint16_t>(_mm_extract_epi16(vh, 0));
}
#endif

// Portable software IEEE-754 float32 -> float16 encoder (used at weight-load time if F16C unavailable)
inline uint16_t float32_to_fp16_portable(float v) {
#if STELLA_HAS_F16C
    if (detect_cpu_caps().f16c) {
        return float32_to_fp16_f16c(v);
    }
#endif
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

// ============================================================================
// 4. Packed Linear Layer (FP32 / F16C / W8A32 + Scalar Fallback)
// ============================================================================

struct LinearLayer {
    int out_dim = 0;
    int in_dim = 0;
    int out_pad16 = 0;
    bool keep_fp32 = false;
    int active_mode = PREC_FP32;

    std::vector<float> bias;          // [out_pad16]
    std::vector<float> w_fp32_pack;   // [out_pad16 / 16, in_dim, 16] (populated when FP32 or keep_fp32)
    std::vector<uint16_t> w_f16_pack; // [out_pad16 / 16, in_dim, 16] (populated when F16C)
    std::vector<int8_t> w_i8_pack;    // [out_pad16 / 16, in_dim, 16] (populated when W8A32)
    std::vector<float> w_scale;       // [out_pad16] (populated when W8A32)

    void init(int out_d, int in_d, const float* w_rowmajor, const float* b_in, int req_mode, bool force_fp32 = false) {
        out_dim = out_d;
        in_dim = in_d;
        out_pad16 = (out_d + 15) & ~15;
        keep_fp32 = force_fp32 || (out_d <= 8) || (in_d <= 8);

        CpuCaps caps = detect_cpu_caps();
        int eff_mode = keep_fp32 ? PREC_FP32 : req_mode;
#if STELLA_HAS_F16C
        if (eff_mode == PREC_F16C && !(caps.avx2 && caps.fma && caps.f16c)) eff_mode = PREC_FP32;
#else
        if (eff_mode == PREC_F16C) eff_mode = PREC_FP32;
#endif
#if STELLA_HAS_AVX2_FMA
        if (eff_mode == PREC_W8A32 && !(caps.avx2 && caps.fma)) eff_mode = PREC_FP32;
#else
        eff_mode = PREC_FP32;
#endif
        active_mode = eff_mode;

        bias.assign(static_cast<size_t>(out_pad16), 0.0f);
        std::memcpy(bias.data(), b_in, static_cast<size_t>(out_d) * sizeof(float));

        int n_panels = out_pad16 / 16;
        size_t pack_size = static_cast<size_t>(n_panels) * static_cast<size_t>(in_dim) * 16;

        w_fp32_pack.clear();
        w_f16_pack.clear();
        w_i8_pack.clear();
        w_scale.clear();

        if (eff_mode == PREC_FP32) {
            w_fp32_pack.assign(pack_size, 0.0f);
            for (int n = 0; n < out_d; ++n) {
                const float* row = w_rowmajor + static_cast<size_t>(n) * in_dim;
                int p = n / 16, r = n % 16;
                for (int k = 0; k < in_dim; ++k) {
                    w_fp32_pack[(static_cast<size_t>(p) * in_dim + k) * 16 + r] = row[k];
                }
            }
        } else if (eff_mode == PREC_F16C) {
            w_f16_pack.assign(pack_size, 0);
            for (int n = 0; n < out_d; ++n) {
                const float* row = w_rowmajor + static_cast<size_t>(n) * in_dim;
                int p = n / 16, r = n % 16;
                for (int k = 0; k < in_dim; ++k) {
                    w_f16_pack[(static_cast<size_t>(p) * in_dim + k) * 16 + r] = float32_to_fp16_portable(row[k]);
                }
            }
        } else {  // PREC_W8A32
            w_i8_pack.assign(pack_size, 0);
            w_scale.assign(static_cast<size_t>(out_pad16), 1.0f);
            for (int n = 0; n < out_d; ++n) {
                const float* row = w_rowmajor + static_cast<size_t>(n) * in_dim;
                float max_abs = 0.0f;
                for (int k = 0; k < in_dim; ++k) {
                    float a = std::fabs(row[k]);
                    if (a > max_abs) max_abs = a;
                }
                float sc = (max_abs > 1e-12f) ? (max_abs / 127.0f) : 1.0f;
                float inv_sc = (max_abs > 1e-12f) ? (127.0f / max_abs) : 0.0f;
                w_scale[n] = sc;
                int p = n / 16, r = n % 16;
                for (int k = 0; k < in_dim; ++k) {
                    int q = static_cast<int>(std::lrint(row[k] * inv_sc));
                    if (q < -127) q = -127;
                    if (q > 127) q = 127;
                    w_i8_pack[(static_cast<size_t>(p) * in_dim + k) * 16 + r] = static_cast<int8_t>(q);
                }
            }
        }
    }
};

// Portable scalar FP32 fallback (used if compiled without AVX2 or running on pre-AVX2 CPU)
inline void gemm_scalar_fp32(
    int M, int N, int K, const float* X, const LinearLayer& L, float* Y,
    bool apply_silu, const float* add_residual
) {
    int n_panels = L.out_pad16 / 16;
    const float* bias = L.bias.data();
    #pragma omp parallel for schedule(static) if (static_cast<int64_t>(M) * N * K >= 524288LL && n_panels >= 4)
    for (int p = 0; p < n_panels; ++p) {
        int n0 = p * 16;
        int n_valid = std::min(16, N - n0);
        const float* wp = L.w_fp32_pack.data() + static_cast<size_t>(p) * K * 16;
        for (int m = 0; m < M; ++m) {
            float acc[16];
            for (int r = 0; r < n_valid; ++r) acc[r] = bias[n0 + r];
            const float* xm = X + static_cast<size_t>(m) * K;
            for (int k = 0; k < K; ++k) {
                float a = xm[k];
                const float* wk = wp + static_cast<size_t>(k) * 16;
                for (int r = 0; r < n_valid; ++r) acc[r] += a * wk[r];
            }
            float* dst = Y + static_cast<size_t>(m) * N + n0;
            for (int r = 0; r < n_valid; ++r) {
                float v = apply_silu ? scalar_silu(acc[r]) : acc[r];
                if (add_residual) v += add_residual[static_cast<size_t>(m) * N + n0 + r];
                dst[r] = v;
            }
        }
    }
}

#if STELLA_HAS_AVX2_FMA
template <int MODE>
STELLA_AVX2_FN inline void gemm_avx2_6x16(
    int M, int N, int K, const float* X, const LinearLayer& L, float* Y,
    bool apply_silu, const float* add_residual
) {
    int n_panels = L.out_pad16 / 16;
    const float* bias = L.bias.data();
    const float* scale = (MODE == PREC_W8A32) ? L.w_scale.data() : nullptr;
    constexpr int KC = 256;

    #pragma omp parallel for schedule(static) if (static_cast<int64_t>(M) * N * K >= 524288LL && n_panels >= 4)
    for (int p = 0; p < n_panels; ++p) {
        int n0 = p * 16;
        int n_valid = std::min(16, N - n0);
        const float* b_fp32_base = (MODE == PREC_FP32) ? (L.w_fp32_pack.data() + static_cast<size_t>(p) * K * 16) : nullptr;
        const uint16_t* b_f16_base = (MODE == PREC_F16C) ? (L.w_f16_pack.data() + static_cast<size_t>(p) * K * 16) : nullptr;
        const int8_t* b_i8_base = (MODE == PREC_W8A32) ? (L.w_i8_pack.data() + static_cast<size_t>(p) * K * 16) : nullptr;
        __m256 bias0 = _mm256_loadu_ps(bias + n0);
        __m256 bias1 = _mm256_loadu_ps(bias + n0 + 8);
        __m256 sc0 = (MODE == PREC_W8A32) ? _mm256_loadu_ps(scale + n0) : _mm256_set1_ps(1.0f);
        __m256 sc1 = (MODE == PREC_W8A32) ? _mm256_loadu_ps(scale + n0 + 8) : _mm256_set1_ps(1.0f);

        for (int k0 = 0; k0 < K; k0 += KC) {
            int k1 = std::min(K, k0 + KC);
            bool is_first = (k0 == 0);
            bool is_last = (k1 == K);

            int m = 0;
            for (; m + 6 <= M; m += 6) {
                __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
                if (is_first) {
                    c00 = _mm256_setzero_ps(); c01 = _mm256_setzero_ps();
                    c10 = _mm256_setzero_ps(); c11 = _mm256_setzero_ps();
                    c20 = _mm256_setzero_ps(); c21 = _mm256_setzero_ps();
                    c30 = _mm256_setzero_ps(); c31 = _mm256_setzero_ps();
                    c40 = _mm256_setzero_ps(); c41 = _mm256_setzero_ps();
                    c50 = _mm256_setzero_ps(); c51 = _mm256_setzero_ps();
                } else if (n_valid == 16) {
                    c00 = _mm256_loadu_ps(Y + static_cast<size_t>(m + 0) * N + n0);
                    c01 = _mm256_loadu_ps(Y + static_cast<size_t>(m + 0) * N + n0 + 8);
                    c10 = _mm256_loadu_ps(Y + static_cast<size_t>(m + 1) * N + n0);
                    c11 = _mm256_loadu_ps(Y + static_cast<size_t>(m + 1) * N + n0 + 8);
                    c20 = _mm256_loadu_ps(Y + static_cast<size_t>(m + 2) * N + n0);
                    c21 = _mm256_loadu_ps(Y + static_cast<size_t>(m + 2) * N + n0 + 8);
                    c30 = _mm256_loadu_ps(Y + static_cast<size_t>(m + 3) * N + n0);
                    c31 = _mm256_loadu_ps(Y + static_cast<size_t>(m + 3) * N + n0 + 8);
                    c40 = _mm256_loadu_ps(Y + static_cast<size_t>(m + 4) * N + n0);
                    c41 = _mm256_loadu_ps(Y + static_cast<size_t>(m + 4) * N + n0 + 8);
                    c50 = _mm256_loadu_ps(Y + static_cast<size_t>(m + 5) * N + n0);
                    c51 = _mm256_loadu_ps(Y + static_cast<size_t>(m + 5) * N + n0 + 8);
                } else {
                    alignas(32) float t[6][16] = {};
                    for (int r = 0; r < 6; ++r) std::memcpy(t[r], Y + static_cast<size_t>(m + r) * N + n0, n_valid * sizeof(float));
                    c00 = _mm256_load_ps(t[0]); c01 = _mm256_load_ps(t[0] + 8);
                    c10 = _mm256_load_ps(t[1]); c11 = _mm256_load_ps(t[1] + 8);
                    c20 = _mm256_load_ps(t[2]); c21 = _mm256_load_ps(t[2] + 8);
                    c30 = _mm256_load_ps(t[3]); c31 = _mm256_load_ps(t[3] + 8);
                    c40 = _mm256_load_ps(t[4]); c41 = _mm256_load_ps(t[4] + 8);
                    c50 = _mm256_load_ps(t[5]); c51 = _mm256_load_ps(t[5] + 8);
                }

                const float* x0 = X + static_cast<size_t>(m + 0) * K;
                const float* x1 = X + static_cast<size_t>(m + 1) * K;
                const float* x2 = X + static_cast<size_t>(m + 2) * K;
                const float* x3 = X + static_cast<size_t>(m + 3) * K;
                const float* x4 = X + static_cast<size_t>(m + 4) * K;
                const float* x5 = X + static_cast<size_t>(m + 5) * K;

                for (int k = k0; k < k1; ++k) {
                    __m256 w0, w1;
                    if constexpr (MODE == PREC_FP32) {
                        w0 = _mm256_loadu_ps(b_fp32_base + static_cast<size_t>(k) * 16);
                        w1 = _mm256_loadu_ps(b_fp32_base + static_cast<size_t>(k) * 16 + 8);
                    } else if constexpr (MODE == PREC_F16C) {
#if STELLA_HAS_F16C
                        w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_f16_base + static_cast<size_t>(k) * 16)));
                        w1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_f16_base + static_cast<size_t>(k) * 16 + 8)));
#else
                        w0 = _mm256_setzero_ps(); w1 = _mm256_setzero_ps();
#endif
                    } else {
                        __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_i8_base + static_cast<size_t>(k) * 16));
                        w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16));
                        w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16, 8)));
                    }
                    __m256 a;
                    a = _mm256_broadcast_ss(x0 + k); c00 = _mm256_fmadd_ps(a, w0, c00); c01 = _mm256_fmadd_ps(a, w1, c01);
                    a = _mm256_broadcast_ss(x1 + k); c10 = _mm256_fmadd_ps(a, w0, c10); c11 = _mm256_fmadd_ps(a, w1, c11);
                    a = _mm256_broadcast_ss(x2 + k); c20 = _mm256_fmadd_ps(a, w0, c20); c21 = _mm256_fmadd_ps(a, w1, c21);
                    a = _mm256_broadcast_ss(x3 + k); c30 = _mm256_fmadd_ps(a, w0, c30); c31 = _mm256_fmadd_ps(a, w1, c31);
                    a = _mm256_broadcast_ss(x4 + k); c40 = _mm256_fmadd_ps(a, w0, c40); c41 = _mm256_fmadd_ps(a, w1, c41);
                    a = _mm256_broadcast_ss(x5 + k); c50 = _mm256_fmadd_ps(a, w0, c50); c51 = _mm256_fmadd_ps(a, w1, c51);
                }

                __m256 rows0[6] = {c00, c10, c20, c30, c40, c50};
                __m256 rows1[6] = {c01, c11, c21, c31, c41, c51};
                for (int r = 0; r < 6; ++r) {
                    __m256 v0 = rows0[r], v1 = rows1[r];
                    if (is_last) {
                        if constexpr (MODE == PREC_W8A32) {
                            v0 = _mm256_fmadd_ps(v0, sc0, bias0);
                            v1 = _mm256_fmadd_ps(v1, sc1, bias1);
                        } else {
                            v0 = _mm256_add_ps(v0, bias0);
                            v1 = _mm256_add_ps(v1, bias1);
                        }
                        if (apply_silu) { v0 = avx2_silu_ps(v0); v1 = avx2_silu_ps(v1); }
                        if (add_residual && n_valid == 16) {
                            const float* res = add_residual + static_cast<size_t>(m + r) * N + n0;
                            v0 = _mm256_add_ps(v0, _mm256_loadu_ps(res));
                            v1 = _mm256_add_ps(v1, _mm256_loadu_ps(res + 8));
                        }
                    }
                    float* dst = Y + static_cast<size_t>(m + r) * N + n0;
                    if (n_valid == 16) {
                        _mm256_storeu_ps(dst, v0);
                        _mm256_storeu_ps(dst + 8, v1);
                    } else {
                        alignas(32) float tmp[16];
                        _mm256_store_ps(tmp, v0);
                        _mm256_store_ps(tmp + 8, v1);
                        if (is_last && add_residual) {
                            const float* res = add_residual + static_cast<size_t>(m + r) * N + n0;
                            for (int j = 0; j < n_valid; ++j) dst[j] = tmp[j] + res[j];
                        } else {
                            for (int j = 0; j < n_valid; ++j) dst[j] = tmp[j];
                        }
                    }
                }
            }

            for (; m < M; ++m) {
                __m256 c0, c1;
                if (is_first) {
                    c0 = _mm256_setzero_ps(); c1 = _mm256_setzero_ps();
                } else if (n_valid == 16) {
                    c0 = _mm256_loadu_ps(Y + static_cast<size_t>(m) * N + n0);
                    c1 = _mm256_loadu_ps(Y + static_cast<size_t>(m) * N + n0 + 8);
                } else {
                    alignas(32) float t[16] = {};
                    std::memcpy(t, Y + static_cast<size_t>(m) * N + n0, n_valid * sizeof(float));
                    c0 = _mm256_load_ps(t); c1 = _mm256_load_ps(t + 8);
                }
                const float* xm = X + static_cast<size_t>(m) * K;
                for (int k = k0; k < k1; ++k) {
                    __m256 w0, w1;
                    if constexpr (MODE == PREC_FP32) {
                        w0 = _mm256_loadu_ps(b_fp32_base + static_cast<size_t>(k) * 16);
                        w1 = _mm256_loadu_ps(b_fp32_base + static_cast<size_t>(k) * 16 + 8);
                    } else if constexpr (MODE == PREC_F16C) {
#if STELLA_HAS_F16C
                        w0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_f16_base + static_cast<size_t>(k) * 16)));
                        w1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_f16_base + static_cast<size_t>(k) * 16 + 8)));
#else
                        w0 = _mm256_setzero_ps(); w1 = _mm256_setzero_ps();
#endif
                    } else {
                        __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b_i8_base + static_cast<size_t>(k) * 16));
                        w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v16));
                        w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v16, 8)));
                    }
                    __m256 a = _mm256_broadcast_ss(xm + k);
                    c0 = _mm256_fmadd_ps(a, w0, c0);
                    c1 = _mm256_fmadd_ps(a, w1, c1);
                }
                if (is_last) {
                    if constexpr (MODE == PREC_W8A32) {
                        c0 = _mm256_fmadd_ps(c0, sc0, bias0);
                        c1 = _mm256_fmadd_ps(c1, sc1, bias1);
                    } else {
                        c0 = _mm256_add_ps(c0, bias0);
                        c1 = _mm256_add_ps(c1, bias1);
                    }
                    if (apply_silu) { c0 = avx2_silu_ps(c0); c1 = avx2_silu_ps(c1); }
                }
                float* dst = Y + static_cast<size_t>(m) * N + n0;
                if (n_valid == 16) {
                    if (is_last && add_residual) {
                        const float* res = add_residual + static_cast<size_t>(m) * N + n0;
                        c0 = _mm256_add_ps(c0, _mm256_loadu_ps(res));
                        c1 = _mm256_add_ps(c1, _mm256_loadu_ps(res + 8));
                    }
                    _mm256_storeu_ps(dst, c0);
                    _mm256_storeu_ps(dst + 8, c1);
                } else {
                    alignas(32) float tmp[16];
                    _mm256_store_ps(tmp, c0);
                    _mm256_store_ps(tmp + 8, c1);
                    if (is_last && add_residual) {
                        const float* res = add_residual + static_cast<size_t>(m) * N + n0;
                        for (int j = 0; j < n_valid; ++j) dst[j] = tmp[j] + res[j];
                    } else {
                        for (int j = 0; j < n_valid; ++j) dst[j] = tmp[j];
                    }
                }
            }
        }
    }
}
#endif

inline void run_linear(
    int M, const float* X, const LinearLayer& L, float* Y,
    bool apply_silu = false, const float* add_residual = nullptr
) {
    if (M <= 0) return;
#if STELLA_HAS_AVX2_FMA
    CpuCaps caps = detect_cpu_caps();
    if (caps.avx2 && caps.fma) {
#if STELLA_HAS_F16C
        if (L.active_mode == PREC_F16C && caps.f16c) {
            gemm_avx2_6x16<PREC_F16C>(M, L.out_dim, L.in_dim, X, L, Y, apply_silu, add_residual);
            return;
        }
#endif
        if (L.active_mode == PREC_W8A32) {
            gemm_avx2_6x16<PREC_W8A32>(M, L.out_dim, L.in_dim, X, L, Y, apply_silu, add_residual);
            return;
        }
        gemm_avx2_6x16<PREC_FP32>(M, L.out_dim, L.in_dim, X, L, Y, apply_silu, add_residual);
        return;
    }
#endif
    gemm_scalar_fp32(M, L.out_dim, L.in_dim, X, L, Y, apply_silu, add_residual);
}

#if STELLA_HAS_AVX2_FMA
STELLA_AVX2_FN inline void layernorm_film_avx2(
    int M, int D, const float* X, const float* nw, const float* nb,
    const float* gamma_s, const float* beta,
    bool has_film, bool film_is_const, const int* menu_idx,
    float* Y
) {
    #pragma omp parallel for schedule(static) if (M >= 64)
    for (int m = 0; m < M; ++m) {
        const float* xr = X + static_cast<size_t>(m) * D;
        float* yr = Y + static_cast<size_t>(m) * D;
        int d = 0;
        __m256 vs = _mm256_setzero_ps();
        for (; d + 8 <= D; d += 8) vs = _mm256_add_ps(vs, _mm256_loadu_ps(xr + d));
        float sum = hsum256_ps(vs);
        for (; d < D; ++d) sum += xr[d];
        float mean = sum / static_cast<float>(D);

        d = 0;
        __m256 vmean = _mm256_set1_ps(mean);
        __m256 vv = _mm256_setzero_ps();
        for (; d + 8 <= D; d += 8) {
            __m256 df = _mm256_sub_ps(_mm256_loadu_ps(xr + d), vmean);
            vv = _mm256_fmadd_ps(df, df, vv);
        }
        float var_sum = hsum256_ps(vv);
        for (; d < D; ++d) {
            float df = xr[d] - mean;
            var_sum += df * df;
        }
        float inv_std = 1.0f / std::sqrt(var_sum / static_cast<float>(D) + 1e-5f);

        int f_row = (!has_film) ? 0 : (film_is_const ? 0 : (menu_idx ? menu_idx[m] : m));
        const float* gs = has_film ? (gamma_s + static_cast<size_t>(f_row) * D) : nullptr;
        const float* bt = has_film ? (beta + static_cast<size_t>(f_row) * D) : nullptr;

        d = 0;
        __m256 vinv = _mm256_set1_ps(inv_std);
        if (!has_film) {
            for (; d + 8 <= D; d += 8) {
                __m256 h = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xr + d), vmean), vinv);
                _mm256_storeu_ps(yr + d, _mm256_fmadd_ps(h, _mm256_loadu_ps(nw + d), _mm256_loadu_ps(nb + d)));
            }
        } else {
            for (; d + 8 <= D; d += 8) {
                __m256 h = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xr + d), vmean), vinv);
                h = _mm256_fmadd_ps(h, _mm256_loadu_ps(nw + d), _mm256_loadu_ps(nb + d));
                _mm256_storeu_ps(yr + d, _mm256_fmadd_ps(h, _mm256_loadu_ps(gs + d), _mm256_loadu_ps(bt + d)));
            }
        }
        for (; d < D; ++d) {
            float h = (xr[d] - mean) * inv_std * nw[d] + nb[d];
            yr[d] = has_film ? (h * gs[d] + bt[d]) : h;
        }
    }
}

STELLA_AVX2_FN inline void add_silu_batch_avx2(
    int tot_P, int PR, const int* pure_menu_idx, const float* root_proj, float* ah0
) {
    #pragma omp parallel for schedule(static) if (tot_P >= 64)
    for (int i = 0; i < tot_P; ++i) {
        const float* rp = root_proj + static_cast<size_t>(pure_menu_idx[i]) * PR;
        float* h = ah0 + static_cast<size_t>(i) * PR;
        int d = 0;
        for (; d + 8 <= PR; d += 8) {
            __m256 v = _mm256_add_ps(_mm256_loadu_ps(h + d), _mm256_loadu_ps(rp + d));
            _mm256_storeu_ps(h + d, avx2_silu_ps(v));
        }
        for (; d < PR; ++d) h[d] = scalar_silu(h[d] + rp[d]);
    }
}
#endif

inline void layernorm_film(
    int M, int D, const float* X, const float* nw, const float* nb,
    const float* gamma_s, const float* beta,
    bool has_film, bool film_is_const, const int* menu_idx,
    float* Y
) {
#if STELLA_HAS_AVX2_FMA
    CpuCaps caps = detect_cpu_caps();
    if (caps.avx2 && caps.fma) {
        layernorm_film_avx2(M, D, X, nw, nb, gamma_s, beta, has_film, film_is_const, menu_idx, Y);
        return;
    }
#endif
    #pragma omp parallel for schedule(static) if (M >= 64)
    for (int m = 0; m < M; ++m) {
        const float* xr = X + static_cast<size_t>(m) * D;
        float* yr = Y + static_cast<size_t>(m) * D;
        float sum = 0.0f;
        for (int d = 0; d < D; ++d) sum += xr[d];
        float mean = sum / static_cast<float>(D);

        float var_sum = 0.0f;
        for (int d = 0; d < D; ++d) {
            float df = xr[d] - mean;
            var_sum += df * df;
        }
        float inv_std = 1.0f / std::sqrt(var_sum / static_cast<float>(D) + 1e-5f);

        int f_row = (!has_film) ? 0 : (film_is_const ? 0 : (menu_idx ? menu_idx[m] : m));
        const float* gs = has_film ? (gamma_s + static_cast<size_t>(f_row) * D) : nullptr;
        const float* bt = has_film ? (beta + static_cast<size_t>(f_row) * D) : nullptr;

        for (int d = 0; d < D; ++d) {
            float h = (xr[d] - mean) * inv_std * nw[d] + nb[d];
            yr[d] = has_film ? (h * gs[d] + bt[d]) : h;
        }
    }
}

// ============================================================================
// 5. PublicProjector Constants & Helpers
// ============================================================================

namespace proj_const {

constexpr float BONUS_PROB[24] = {
    0.3f, 0.6f, 0.9f, 1.0f,
    0.3f, 0.6f, 0.9f, 1.0f,
    0.3f, 0.6f, 0.9f, 1.0f,
    0.3f, 0.6f, 0.9f, 1.0f,
    0.3f, 0.6f, 0.9f, 1.0f,
    0.0f, 0.0f, 0.0f, 0.0f
};
constexpr float SUMMARY_SCALE[8] = {9.0f, 54.0f, 54.0f, 54.0f, 9.0f, 54.0f, 9.0f, 6.0f};
constexpr float PROJ_PRICES[7] = {60.0f, 120.0f, 180.0f, 260.0f, 340.0f, 540.0f, 740.0f};
constexpr float PROJ_DRINK_PRICES[6] = {100.0f, 160.0f, 200.0f, 100.0f, 160.0f, 200.0f};
constexpr float PROJ_THRESHOLDS[16] = {
    40.0f, 60.0f, 100.0f, 120.0f, 160.0f, 180.0f, 200.0f, 260.0f,
    340.0f, 540.0f, 740.0f, 360.0f, 620.0f, 960.0f, 1500.0f, 2240.0f
};
constexpr float QUOTE_PRICES[15] = {
    0.0f, 40.0f, 50.0f, 60.0f, 90.0f, 100.0f, 120.0f, 140.0f,
    160.0f, 180.0f, 200.0f, 260.0f, 340.0f, 540.0f, 740.0f
};

inline void compute_enhance_8(const float* inv252, const float* ebel24, float out8[8]) {
    float m = 0.0f, u = 0.0f, v = 0.0f;
    for (int rq = 0; rq < 6; ++rq) {
        for (int t = 0; t < 7; ++t) {
            const float* base = inv252 + (rq * 7 + t) * 6;
            for (int lv0 = 0; lv0 < 5; ++lv0) {
                float cnt = base[lv0];
                if (cnt == 0.0f) continue;
                int lv = lv0 + 1;
                m += cnt;
                if (t > lv) u += cnt;
                if (t - lv >= 2) v += cnt;
            }
        }
    }
    float p = 0.0f;
    for (int i = 0; i < 24; ++i) p += ebel24[i] * BONUS_PROB[i];
    float k = m < 3.0f ? m : 3.0f;
    auto avoid = [&](float cnt) -> float {
        float res = 1.0f;
        for (int j = 0; j < 3; ++j) {
            if (k > static_cast<float>(j)) {
                float num = cnt - static_cast<float>(j);
                if (num < 0.0f) num = 0.0f;
                float den = m - static_cast<float>(j);
                if (den < 1.0f) den = 1.0f;
                res *= num / den;
            }
        }
        return res;
    };
    float p0 = avoid(m - u);
    float p2 = p * (1.0f - avoid(m - v));
    float p1 = 1.0f - p0 - p2;
    if (p1 < 0.0f) p1 = 0.0f;
    out8[0] = p0;
    out8[1] = p1;
    out8[2] = p2;
    out8[3] = (1.0f - p0 + p2) * 0.5f;
    out8[4] = p;
    out8[5] = m / 36.0f;
    out8[6] = u / 36.0f;
    out8[7] = v / 36.0f;
}

inline int argmax_slice(const float* p, int n) {
    int best = 0;
    float bv = p[0];
    for (int i = 1; i < n; ++i) {
        if (p[i] > bv) { bv = p[i]; best = i; }
    }
    return best;
}

}  // namespace proj_const

// ============================================================================
// 6. StellaNNModel + Reusable Forward Scratch
// ============================================================================

struct FilmBlock {
    std::vector<float> nw, nb;
    LinearLayer film, fc1, fc2;
};

struct ForwardScratch {
    std::vector<float> roles, global_, inv252;
    std::vector<float> role_tmp, role_h, tokens;
    std::vector<float> g0, g1, ctx_in, ctx0, ctx1, norm, res0, res1, packet;
    std::vector<float> root_proj, off0, offset;
    std::vector<float> act_pkt, ah0, ah1, ah2, residual, base_q, actor_q, rewards_p;
    std::vector<int> tail_selected, pure_menu_idx, act_menu_idx;
    std::vector<uint8_t> tail_select, tail_term;
    std::vector<float> r_in, r_cur, r_tmp, r_h, r_ff, cond4, film_gb, film_gs, film_bt;
    std::vector<float> a_in, a_cur, a_tmp, a_h, a_ff, qh_out, raw_delta, gathered_q;
    std::vector<float> sg_h, sg_logit, g_b, eh_out, raw_early, lh_out, raw_late;
    std::vector<float> sv_h, sp_h, sp_logits, ap_h, ap_logits;
    std::vector<double> pure_sum_b, anchor_sum_b, delta_sum_b;
    std::vector<int> pure_cnt_b;
    std::vector<float> anchor_q;
};

class StellaNNModel {
public:
    StellaNNModelConfig cfg;

    // Cadenza-II pure_core
    LinearLayer role_0, role_1, global_0, global_1, context_0, context_1;
    LinearLayer residual_0_0, residual_0_1, root_proj, offset_0, offset_1;
    LinearLayer act_proj, act_0, act_1, act_2;
    std::vector<float> residual_gamma;

    // F20 tail_action residual
    LinearLayer tail_h, tail_o;

    // Joint root trunk
    LinearLayer root_in0, root_in2;
    std::vector<FilmBlock> rb;
    std::vector<float> root_nw, root_nb;

    // Joint action trunk
    LinearLayer act_in0, act_in2;
    std::vector<FilmBlock> ab;
    std::vector<float> act_nw, act_nb;

    // Heads
    LinearLayer sv0, sv2;
    LinearLayer qh, qo;
    LinearLayer sp0, sp2;
    LinearLayer ap0, ap2;
    LinearLayer sg0, sg2, eh, eo, lh, lo;

    // Static projector lookup tables
    std::vector<float> route_table;   // [47 * 12]
    std::vector<float> event_prob;    // [87 * 4]
    std::vector<float> event_delta;   // [87 * 4]

    // Expected total float count in flat weight payload (canonical order documented below)
    static size_t expected_weight_floats(const StellaNNModelConfig& c) {
        auto lin = [](int out_d, int in_d) -> size_t {
            return static_cast<size_t>(out_d) * static_cast<size_t>(in_d) + static_cast<size_t>(out_d);
        };
        const int W = c.width;
        const int PR = c.pure_root_dim;
        const int PA = c.pure_action_dim;
        const int CS = c.cond_state_dim;
        const int CA = c.cond_action_dim;
        const int TH = c.tail_hidden_dim;
        const int HH = c.head_hidden_dim;

        size_t tot = 0;
        // pure_core
        tot += lin(256, 140) + lin(256, 256);
        tot += lin(512, 310) + lin(256, 512);
        tot += lin(1024, 1754) + lin(512, 1024);
        tot += lin(1024, 512) + lin(512, 1024);
        tot += lin(PR, 1242) + lin(128, 1242) + lin(1, 128);
        tot += lin(PR, 754) + lin(256, PR) + lin(PA, 256) + lin(1, PA);
        tot += 512;  // residual_gamma
        // tail_action
        tot += lin(TH, 1249) + lin(1, TH);
        const size_t block_floats = static_cast<size_t>(W) * 2 + lin(W * 2, 4) + lin(W * 2, W) + lin(W, W * 2);
        // root_in + root_blocks + root_norm
        tot += lin(W, PR + CS) + lin(W, W);
        if (c.state_blocks > 0) tot += static_cast<size_t>(c.state_blocks) * block_floats;
        tot += static_cast<size_t>(W) * 2;
        // act_in + action_blocks + act_norm
        tot += lin(W, W + PA + 2 + CA) + lin(W, W);
        if (c.action_blocks > 0) tot += static_cast<size_t>(c.action_blocks) * block_floats;
        tot += static_cast<size_t>(W) * 2;
        // heads: state_val, q_head, state_prob, action_prob
        tot += lin(HH, W) + lin(1, HH);
        tot += lin(HH, W) + lin(1, HH);
        tot += lin(HH, W) + lin(3, HH);
        tot += lin(HH, W) + lin(3, HH);
        // optional v4 dual-stage gated residual head
        if (c.dual_stage_head != 0) {
            const int SG = c.stage_gate_dim > 0 ? c.stage_gate_dim : 64;
            tot += lin(SG, W) + lin(1, SG);
            tot += lin(HH, W) + lin(1, HH);
            tot += lin(HH, W) + lin(1, HH);
        }
        return tot;
    }

    bool load_from_flat(
        const StellaNNModelConfig& config,
        const float* flat_weights,
        size_t n_floats,
        const float* route_table_564,
        const float* event_prob_348,
        const float* event_delta_348
    ) {
        if (!flat_weights || !route_table_564 || !event_prob_348 || !event_delta_348) return false;
        if (n_floats != expected_weight_floats(config)) return false;

        cfg = config;
        const int W = cfg.width;
        const int PR = cfg.pure_root_dim;
        const int PA = cfg.pure_action_dim;
        const int CS = cfg.cond_state_dim;
        const int CA = cfg.cond_action_dim;
        const int TH = cfg.tail_hidden_dim;
        const int HH = cfg.head_hidden_dim;
        const int pm = cfg.precision_mode;

        size_t cur = 0;
        auto take_vec = [&](std::vector<float>& dst, int n) {
            dst.assign(flat_weights + cur, flat_weights + cur + n);
            cur += static_cast<size_t>(n);
        };
        auto take_lin = [&](LinearLayer& L, int out_d, int in_d, bool force_fp32 = false) {
            const float* w = flat_weights + cur;
            cur += static_cast<size_t>(out_d) * static_cast<size_t>(in_d);
            const float* b = flat_weights + cur;
            cur += static_cast<size_t>(out_d);
            L.init(out_d, in_d, w, b, pm, force_fp32);
        };

        // 1. pure_core
        take_lin(role_0, 256, 140);
        take_lin(role_1, 256, 256);
        take_lin(global_0, 512, 310);
        take_lin(global_1, 256, 512);
        take_lin(context_0, 1024, 1754);
        take_lin(context_1, 512, 1024);
        take_lin(residual_0_0, 1024, 512);
        take_lin(residual_0_1, 512, 1024);
        take_lin(root_proj, PR, 1242);
        take_lin(offset_0, 128, 1242);
        take_lin(offset_1, 1, 128, true);
        take_lin(act_proj, PR, 754);
        take_lin(act_0, 256, PR);
        take_lin(act_1, PA, 256);
        take_lin(act_2, 1, PA, true);
        take_vec(residual_gamma, 512);

        // 2. tail_action (tiny: keep FP32 for exact F20 endgame residual)
        take_lin(tail_h, TH, 1249, true);
        take_lin(tail_o, 1, TH, true);

        // 3. joint root trunk
        take_lin(root_in0, W, PR + CS);
        take_lin(root_in2, W, W);
        rb.resize(static_cast<size_t>(cfg.state_blocks));
        for (int i = 0; i < cfg.state_blocks; ++i) {
            take_vec(rb[i].nw, W);
            take_vec(rb[i].nb, W);
            take_lin(rb[i].film, W * 2, 4, true);
            take_lin(rb[i].fc1, W * 2, W);
            take_lin(rb[i].fc2, W, W * 2);
        }
        take_vec(root_nw, W);
        take_vec(root_nb, W);

        // 4. joint action trunk
        take_lin(act_in0, W, W + PA + 2 + CA);
        take_lin(act_in2, W, W);
        ab.resize(static_cast<size_t>(cfg.action_blocks));
        for (int i = 0; i < cfg.action_blocks; ++i) {
            take_vec(ab[i].nw, W);
            take_vec(ab[i].nb, W);
            take_lin(ab[i].film, W * 2, 4, true);
            take_lin(ab[i].fc1, W * 2, W);
            take_lin(ab[i].fc2, W, W * 2);
        }
        take_vec(act_nw, W);
        take_vec(act_nb, W);

        // 5. output heads
        take_lin(sv0, HH, W);
        take_lin(sv2, 1, HH, true);
        take_lin(qh, HH, W);
        take_lin(qo, 1, HH, true);
        take_lin(sp0, HH, W);
        take_lin(sp2, 3, HH, true);
        take_lin(ap0, HH, W);
        take_lin(ap2, 3, HH, true);

        // 5b. optional v4 dual-stage gated residual head
        if (cfg.dual_stage_head != 0) {
            const int SG = cfg.stage_gate_dim > 0 ? cfg.stage_gate_dim : 64;
            take_lin(sg0, SG, W, true);
            take_lin(sg2, 1, SG, true);
            take_lin(eh, HH, W);
            take_lin(eo, 1, HH, true);
            take_lin(lh, HH, W);
            take_lin(lo, 1, HH, true);
        }

        route_table.assign(route_table_564, route_table_564 + 47 * 12);
        event_prob.assign(event_prob_348, event_prob_348 + 87 * 4);
        event_delta.assign(event_delta_348, event_delta_348 + 87 * 4);
        return cur == n_floats;
    }

    // Core helper: run pure_roots + joint_root trunk -> populates sc.root_proj, sc.r_cur, sc.cond4, cond_const
    void run_roots_and_joint_root(
        int B,
        const float* pure_rows,
        const int32_t* pure_offsets,
        const float* cond_state,
        int in_cs_dim,
        ForwardScratch& sc,
        bool& out_cond_const,
        int& out_n_cond
    ) const {
        const int W = cfg.width;
        const int PR = cfg.pure_root_dim;
        const int CS = cfg.cond_state_dim;

        sc.roles.resize(static_cast<size_t>(B) * 3 * 140);
        sc.global_.resize(static_cast<size_t>(B) * 310);
        sc.inv252.resize(static_cast<size_t>(B) * 252);

        #pragma omp parallel for schedule(static) if (B >= 32)
        for (int b = 0; b < B; ++b) {
            const float* row = pure_rows + static_cast<size_t>(pure_offsets[b]) * 958;
            float* inv = sc.inv252.data() + static_cast<size_t>(b) * 252;
            for (int i = 0; i < 252; ++i) inv[i] = row[i] * 9.0f;

            for (int r = 0; r < 3; ++r) {
                float* dst = sc.roles.data() + (static_cast<size_t>(b) * 3 + r) * 140;
                std::memcpy(dst, row + r * 84, 84 * sizeof(float));
                std::memcpy(dst + 84, row + 252 + r * 24, 24 * sizeof(float));
                std::memcpy(dst + 108, row + 324 + r * 14, 14 * sizeof(float));
                std::memcpy(dst + 122, row + 729 + r * 16, 16 * sizeof(float));
                dst[138] = (r == 0) ? 1.0f : 0.0f;
                dst[139] = row[565 + 8 + r];
            }

            float* gdst = sc.global_.data() + static_cast<size_t>(b) * 310;
            int pos = 0;
            std::memcpy(gdst + pos, row + 366, 24 * sizeof(float)); pos += 24;
            for (int i = 0; i < 24; ++i) gdst[pos++] = row[390 + i * 2] + row[390 + i * 2 + 1];
            std::memcpy(gdst + pos, row + 438, 10 * sizeof(float)); pos += 10;
            std::memcpy(gdst + pos, row + 448, 5 * sizeof(float));  pos += 5;
            std::memcpy(gdst + pos, row + 453, 3 * sizeof(float));  pos += 3;
            std::memcpy(gdst + pos, row + 456, 13 * sizeof(float)); pos += 13;
            std::memcpy(gdst + pos, row + 469, 3 * sizeof(float));  pos += 3;
            std::memcpy(gdst + pos, row + 565, 7 * sizeof(float));  pos += 7;
            std::memcpy(gdst + pos, row + 565 + 11, 4 * sizeof(float)); pos += 4;
            std::memcpy(gdst + pos, row + 580, 28 * sizeof(float)); pos += 28;
            std::memcpy(gdst + pos, row + 608, 29 * sizeof(float)); pos += 29;
            std::memcpy(gdst + pos, row + 637, 87 * sizeof(float)); pos += 87;
            gdst[pos++] = row[724];
            std::memcpy(gdst + pos, row + 726, 3 * sizeof(float));  pos += 3;
            std::memcpy(gdst + pos, row + 777, 32 * sizeof(float)); pos += 32;
            int node = static_cast<int>(std::lrint(row[448] * 46.0f));
            if (node < 0) node = 0;
            if (node > 46) node = 46;
            std::memcpy(gdst + pos, route_table.data() + node * 12, 12 * sizeof(float)); pos += 12;

            float enh8[8];
            proj_const::compute_enhance_8(inv, row + 366, enh8);
            std::memcpy(gdst + pos, enh8, 8 * sizeof(float)); pos += 8;

            float w[3], owned[3], elig[3], defc[3], sat[3];
            float w_sum = 0.0f;
            for (int r = 0; r < 3; ++r) {
                float ow = 0.0f, el = 0.0f, df = 0.0f, st = 0.0f;
                for (int q = 0; q < 2; ++q) {
                    int rq = r * 2 + q;
                    for (int t = 0; t < 7; ++t) {
                        const float* base = inv + (rq * 7 + t) * 6;
                        for (int lv0 = 0; lv0 < 6; ++lv0) {
                            float cnt = base[lv0];
                            if (cnt == 0.0f) continue;
                            int lv = lv0 + 1;
                            ow += cnt;
                            if (lv < 6) el += cnt;
                            else st += cnt;
                            if (t > lv) df += cnt * static_cast<float>(t - lv);
                        }
                    }
                }
                float cut = (r == 0) ? 6.0f : 5.0f;
                float diff = cut - ow;
                if (diff < 0.0f) diff = 0.0f;
                if (diff > 4.0f) diff = 4.0f;
                float raw_w = 30.0f * diff - 10.0f;
                if (raw_w < 1.0f) raw_w = 1.0f;
                if (raw_w > 100.0f) raw_w = 100.0f;
                w[r] = ((r == 0) ? 4.0f : 3.0f) * raw_w;
                w_sum += w[r];
                owned[r] = ow / 12.0f;
                elig[r] = el / 12.0f;
                defc[r] = df / 72.0f;
                sat[r] = st / 12.0f;
            }
            gdst[pos++] = w[0] / 400.0f; gdst[pos++] = w[1] / 400.0f; gdst[pos++] = w[2] / 400.0f;
            gdst[pos++] = w_sum / 1000.0f;
            gdst[pos++] = owned[0]; gdst[pos++] = owned[1]; gdst[pos++] = owned[2];
            gdst[pos++] = elig[0];  gdst[pos++] = elig[1];  gdst[pos++] = elig[2];
            gdst[pos++] = defc[0];  gdst[pos++] = defc[1];  gdst[pos++] = defc[2];
            gdst[pos++] = sat[0];   gdst[pos++] = sat[1];   gdst[pos++] = sat[2];
            gdst[pos++] = (row[456] < 0.0f) ? 1.0f : 0.0f;
        }

        // pure_core root MLP
        sc.role_tmp.resize(static_cast<size_t>(B) * 3 * 256);
        sc.role_h.resize(static_cast<size_t>(B) * 3 * 256);
        run_linear(B * 3, sc.roles.data(), role_0, sc.role_tmp.data(), true);
        run_linear(B * 3, sc.role_tmp.data(), role_1, sc.role_h.data(), true);

        sc.tokens.resize(static_cast<size_t>(B) * 3 * 396);
        for (int i = 0; i < B * 3; ++i) {
            std::memcpy(sc.tokens.data() + static_cast<size_t>(i) * 396, sc.roles.data() + static_cast<size_t>(i) * 140, 140 * sizeof(float));
            std::memcpy(sc.tokens.data() + static_cast<size_t>(i) * 396 + 140, sc.role_h.data() + static_cast<size_t>(i) * 256, 256 * sizeof(float));
        }

        sc.g0.resize(static_cast<size_t>(B) * 512);
        sc.g1.resize(static_cast<size_t>(B) * 256);
        run_linear(B, sc.global_.data(), global_0, sc.g0.data(), true);
        run_linear(B, sc.g0.data(), global_1, sc.g1.data(), true);

        sc.ctx_in.resize(static_cast<size_t>(B) * 1754);
        for (int b = 0; b < B; ++b) {
            float* dst = sc.ctx_in.data() + static_cast<size_t>(b) * 1754;
            std::memcpy(dst, sc.global_.data() + static_cast<size_t>(b) * 310, 310 * sizeof(float));
            std::memcpy(dst + 310, sc.g1.data() + static_cast<size_t>(b) * 256, 256 * sizeof(float));
            std::memcpy(dst + 566, sc.tokens.data() + static_cast<size_t>(b) * 1188, 1188 * sizeof(float));
        }
        sc.ctx0.resize(static_cast<size_t>(B) * 1024);
        sc.ctx1.resize(static_cast<size_t>(B) * 512);
        run_linear(B, sc.ctx_in.data(), context_0, sc.ctx0.data(), true);
        run_linear(B, sc.ctx0.data(), context_1, sc.ctx1.data(), true);

        sc.norm.resize(static_cast<size_t>(B) * 512);
        for (int b = 0; b < B; ++b) {
            const float* c = sc.ctx1.data() + static_cast<size_t>(b) * 512;
            float* n = sc.norm.data() + static_cast<size_t>(b) * 512;
            float sq = 0.0f;
            for (int d = 0; d < 512; ++d) sq += c[d] * c[d];
            float inv_rms = 1.0f / std::sqrt(sq / 512.0f + 1e-6f);
            for (int d = 0; d < 512; ++d) n[d] = c[d] * inv_rms * residual_gamma[d];
        }
        sc.res0.resize(static_cast<size_t>(B) * 1024);
        sc.res1.resize(static_cast<size_t>(B) * 512);
        run_linear(B, sc.norm.data(), residual_0_0, sc.res0.data(), true);
        run_linear(B, sc.res0.data(), residual_0_1, sc.res1.data(), false);

        constexpr float inv_sqrt2 = 0.7071067811865475f;
        sc.packet.resize(static_cast<size_t>(B) * 1242);
        for (int b = 0; b < B; ++b) {
            float* dst = sc.packet.data() + static_cast<size_t>(b) * 1242;
            const float* c = sc.ctx1.data() + static_cast<size_t>(b) * 512;
            const float* r = sc.res1.data() + static_cast<size_t>(b) * 512;
            for (int d = 0; d < 512; ++d) dst[d] = c[d] + r[d] * inv_sqrt2;
            std::memcpy(dst + 512, sc.global_.data() + static_cast<size_t>(b) * 310, 310 * sizeof(float));
            std::memcpy(dst + 822, sc.roles.data() + static_cast<size_t>(b) * 420, 420 * sizeof(float));
        }

        sc.root_proj.resize(static_cast<size_t>(B) * PR);
        run_linear(B, sc.packet.data(), root_proj, sc.root_proj.data(), false);

        // Joint root trunk with automatic cond_state_dim alignment (148/160)
        bool cond_const = true;
        for (int b = 1; b < B && cond_const; ++b) {
            const float* c0 = cond_state;
            const float* cb = cond_state + static_cast<size_t>(b) * in_cs_dim;
            if (cb[0] != c0[0] || cb[1] != c0[1] || cb[2] != c0[2] || cb[3] != c0[3]) cond_const = false;
        }
        int n_cond = cond_const ? 1 : B;
        sc.cond4.resize(static_cast<size_t>(n_cond) * 4);
        for (int i = 0; i < n_cond; ++i) {
            std::memcpy(sc.cond4.data() + i * 4, cond_state + static_cast<size_t>(i) * in_cs_dim, 4 * sizeof(float));
        }

        int copy_cs = std::min(in_cs_dim, CS);
        sc.r_in.assign(static_cast<size_t>(B) * (PR + CS), 0.0f);
        for (int b = 0; b < B; ++b) {
            float* dst = sc.r_in.data() + static_cast<size_t>(b) * (PR + CS);
            std::memcpy(dst, sc.root_proj.data() + static_cast<size_t>(b) * PR, static_cast<size_t>(PR) * sizeof(float));
            std::memcpy(dst + PR, cond_state + static_cast<size_t>(b) * in_cs_dim, static_cast<size_t>(copy_cs) * sizeof(float));
        }

        sc.r_tmp.resize(static_cast<size_t>(B) * W);
        sc.r_cur.resize(static_cast<size_t>(B) * W);
        sc.r_h.resize(static_cast<size_t>(B) * W);
        sc.r_ff.resize(static_cast<size_t>(B) * W * 2);
        sc.film_gb.resize(static_cast<size_t>(n_cond) * W * 2);
        sc.film_gs.resize(static_cast<size_t>(n_cond) * W);
        sc.film_bt.resize(static_cast<size_t>(n_cond) * W);

        run_linear(B, sc.r_in.data(), root_in0, sc.r_tmp.data(), true);
        run_linear(B, sc.r_tmp.data(), root_in2, sc.r_cur.data(), false);

        for (int bi = 0; bi < cfg.state_blocks; ++bi) {
            run_linear(n_cond, sc.cond4.data(), rb[bi].film, sc.film_gb.data(), false);
            for (int i = 0; i < n_cond; ++i) {
                for (int d = 0; d < W; ++d) {
                    sc.film_gs[static_cast<size_t>(i) * W + d] = 1.0f + std::tanh(sc.film_gb[static_cast<size_t>(i) * W * 2 + d]);
                    sc.film_bt[static_cast<size_t>(i) * W + d] = sc.film_gb[static_cast<size_t>(i) * W * 2 + W + d];
                }
            }
            layernorm_film(B, W, sc.r_cur.data(), rb[bi].nw.data(), rb[bi].nb.data(),
                           sc.film_gs.data(), sc.film_bt.data(), true, cond_const, nullptr, sc.r_h.data());
            run_linear(B, sc.r_h.data(), rb[bi].fc1, sc.r_ff.data(), true);
            run_linear(B, sc.r_ff.data(), rb[bi].fc2, sc.r_tmp.data(), false, sc.r_cur.data());
            std::swap(sc.r_cur, sc.r_tmp);
        }
        layernorm_film(B, W, sc.r_cur.data(), root_nw.data(), root_nb.data(),
                       nullptr, nullptr, false, true, nullptr, sc.r_tmp.data());
        std::swap(sc.r_cur, sc.r_tmp);

        out_cond_const = cond_const;
        out_n_cond = n_cond;
    }

    // Fast state-value & graduation-prob leaf evaluator (skips all action branches!)
    void predict_state_value_batch(
        int B,
        const float* pure_rows,
        const int32_t* pure_offsets,
        const float* cond_state,
        int in_cs_dim,
        float* out_v_state,
        float* out_state_probs,  // [B * 3] nullable
        ForwardScratch& sc
    ) const {
        if (B <= 0) return;
        bool cond_const = true;
        int n_cond = 1;
        run_roots_and_joint_root(B, pure_rows, pure_offsets, cond_state, in_cs_dim, sc, cond_const, n_cond);

        const int HH = cfg.head_hidden_dim;
        if (out_v_state) {
            sc.sv_h.resize(static_cast<size_t>(B) * HH);
            run_linear(B, sc.r_cur.data(), sv0, sc.sv_h.data(), true);
            run_linear(B, sc.sv_h.data(), sv2, out_v_state, false);
        }
        if (out_state_probs) {
            sc.sp_h.resize(static_cast<size_t>(B) * HH);
            sc.sp_logits.resize(static_cast<size_t>(B) * 3);
            run_linear(B, sc.r_cur.data(), sp0, sc.sp_h.data(), true);
            run_linear(B, sc.sp_h.data(), sp2, sc.sp_logits.data(), false);
            for (int i = 0; i < B * 3; ++i) out_state_probs[i] = scalar_sigmoid(sc.sp_logits[i]);
        }
    }

    // Full or rollout-only batched forward pass
    void forward_batch(
        int B,
        const float* pure_rows,
        const int32_t* pure_offsets,
        const float* cond_state,
        int in_cs_dim,
        const float* cond_actions,
        int in_ca_dim,
        const int64_t* joint_to_pure,  // menu-local 0..P_b-1 or -1
        const int32_t* act_offsets,
        bool rollout_only,
        const ForwardOutputView& out,
        ForwardScratch& sc
    ) const {
        if (B <= 0) return;
        const int tot_P = pure_offsets[B];
        const int tot_A = act_offsets[B];
        const int W = cfg.width;
        const int PR = cfg.pure_root_dim;
        const int PA = cfg.pure_action_dim;
        const int CA = cfg.cond_action_dim;
        const int TH = cfg.tail_hidden_dim;
        const int HH = cfg.head_hidden_dim;

        // 1. Roots + joint root trunk
        bool cond_const = true;
        int n_cond = 1;
        run_roots_and_joint_root(B, pure_rows, pure_offsets, cond_state, in_cs_dim, sc, cond_const, n_cond);

        // offset head from pure_core packet
        sc.off0.resize(static_cast<size_t>(B) * 128);
        sc.offset.resize(static_cast<size_t>(B));
        run_linear(B, sc.packet.data(), offset_0, sc.off0.data(), true);
        run_linear(B, sc.off0.data(), offset_1, sc.offset.data(), false);

        // 2. Inline PublicProjector::actions
        sc.pure_menu_idx.resize(static_cast<size_t>(tot_P));
        for (int b = 0; b < B; ++b) {
            for (int p = pure_offsets[b]; p < pure_offsets[b + 1]; ++p) sc.pure_menu_idx[p] = b;
        }
        sc.act_pkt.resize(static_cast<size_t>(tot_P) * 754);
        sc.base_q.resize(static_cast<size_t>(tot_P));
        sc.rewards_p.resize(static_cast<size_t>(tot_P));
        sc.tail_selected.resize(static_cast<size_t>(tot_P));
        sc.tail_select.resize(static_cast<size_t>(tot_P));
        sc.tail_term.resize(static_cast<size_t>(tot_P));

        std::vector<int> tail_roots;
        for (int b = 0; b < B; ++b) {
            const float* r = pure_rows + static_cast<size_t>(pure_offsets[b]) * 958;
            bool shop = (r[438 + 8] == 1.0f);
            bool page = (r[438 + 5] == 1.0f || r[438 + 6] == 1.0f);
            int node_i = static_cast<int>(std::lrint(r[448] * 46.0f));
            int floor_i = static_cast<int>(std::lrint(r[449] * 20.0f));
            int coins_i = static_cast<int>(std::lrint(r[456] * 2000.0f));
            if (node_i == 46 && floor_i == 20 && (shop || (page && r[565 + 12] == 1.0f)) &&
                (r[453 + 0] == 1.0f || r[453 + 2] == 1.0f) && coins_i <= cfg.max_coins) {
                tail_roots.push_back(b);
            }
        }

        #pragma omp parallel for schedule(static) if (tot_P >= 64)
        for (int i = 0; i < tot_P; ++i) {
            int b = sc.pure_menu_idx[i];
            const float* row = pure_rows + static_cast<size_t>(i) * 958;
            float* dst = sc.act_pkt.data() + static_cast<size_t>(i) * 754;

            const float* kind = row + 809;
            const float* nums = row + 823;
            const float* card = row + 829;
            const float* wallet = row + 456;
            const float* source = row + 565;

            bool is_sel = (kind[0] > 0.0f);
            bool is_new = (card[1] > 0.0f) && is_sel;
            int selected = proj_const::argmax_slice(card + 2, 3);
            int qual = proj_const::argmax_slice(card + 5, 2);
            int tgt = proj_const::argmax_slice(card + 7, 7);
            int old_lv = proj_const::argmax_slice(card + 14, 7);
            int new_lv = proj_const::argmax_slice(card + 21, 7);

            sc.tail_selected[i] = selected;
            sc.tail_select[i] = is_sel ? 1 : 0;
            sc.rewards_p[i] = nums[5] * 6.0f;

            bool node_end = std::lrint(row[448] * 46.0f) > 45;
            bool term = (is_sel && ((source[13] > 0.0f) || ((source[11] > 0.0f) && node_end)))
                     || ((kind[5] > 0.0f) && ((row[453 + 2] > 0.0f) || ((row[453 + 0] > 0.0f) && node_end)))
                     || ((kind[9] > 0.0f) && node_end);
            sc.tail_term[i] = term ? 1 : 0;

            int pos = 0;
            std::memcpy(dst + pos, kind, 14 * sizeof(float)); pos += 14;
            dst[pos++] = nums[0]; dst[pos++] = nums[1]; dst[pos++] = nums[3]; dst[pos++] = nums[4]; dst[pos++] = nums[5];
            std::memcpy(dst + pos, card, 28 * sizeof(float)); pos += 28;
            dst[pos++] = card[29]; dst[pos++] = card[30];
            std::memcpy(dst + pos, row + 860, 87 * sizeof(float)); pos += 87;
            std::memcpy(dst + pos, row + 947, 10 * sizeof(float)); pos += 10;

            const float* tok = sc.tokens.data() + (static_cast<size_t>(b) * 3 + selected) * 396;
            if (is_sel) std::memcpy(dst + pos, tok, 396 * sizeof(float));
            else std::memset(dst + pos, 0, 396 * sizeof(float));
            pos += 396;

            float post_inv[252];
            std::memcpy(post_inv, sc.inv252.data() + static_cast<size_t>(b) * 252, 252 * sizeof(float));
            const float* before_role = sc.roles.data() + (static_cast<size_t>(b) * 3 + selected) * 140;
            float* after_dst = dst + pos;

            if (!is_sel) {
                std::memset(after_dst, 0, 140 * sizeof(float));
            } else {
                float post_role_inv[84];
                std::memcpy(post_role_inv, before_role, 84 * sizeof(float));
                int add_pos = qual * 42 + tgt * 6 + (new_lv > 1 ? new_lv - 1 : 0);
                post_role_inv[add_pos] += (1.0f / 9.0f);
                post_inv[selected * 84 + add_pos] += 1.0f;
                if (!is_new) {
                    int rem_pos = qual * 42 + tgt * 6 + (old_lv > 1 ? old_lv - 1 : 0);
                    post_role_inv[rem_pos] -= (1.0f / 9.0f);
                    post_inv[selected * 84 + rem_pos] -= 1.0f;
                }
                float pools24[24];
                std::memcpy(pools24, before_role + 84, 24 * sizeof(float));
                if (is_new) {
                    int offset_q = qual * 3;
                    float pcnt_f = 0.0f;
                    if (qual == 0) pcnt_f = pools24[1] + pools24[3] + pools24[5];
                    else { for (int m = 3; m < 12; ++m) pcnt_f += pools24[m * 2 + 1]; }
                    int pcnt = static_cast<int>(std::lrint(pcnt_f));
                    int rem_idx = offset_q + static_cast<int>(std::lrint(card[28] * 9.0f)) - 1;
                    int last_idx = offset_q + pcnt - 1;
                    if (rem_idx < 0) rem_idx = 0; if (rem_idx > 11) rem_idx = 11;
                    if (last_idx < 0) last_idx = 0; if (last_idx > 11) last_idx = 11;
                    float rep0 = pools24[last_idx * 2], rep1 = pools24[last_idx * 2 + 1];
                    pools24[rem_idx * 2] = rep0; pools24[rem_idx * 2 + 1] = rep1;
                    pools24[last_idx * 2] = 0.0f; pools24[last_idx * 2 + 1] = 0.0f;
                }
                std::memcpy(after_dst, post_role_inv, 84 * sizeof(float));
                std::memcpy(after_dst + 84, pools24, 24 * sizeof(float));
                std::memcpy(after_dst + 108, before_role + 108, 14 * sizeof(float));
                for (int q = 0; q < 2; ++q) {
                    float c_sum = 0.0f, lv_sum = 0.0f, eff_sum = 0.0f, def_sum = 0.0f, imp_sum = 0.0f;
                    for (int t = 0; t < 7; ++t) {
                        for (int lv0 = 0; lv0 < 6; ++lv0) {
                            float cnt = post_role_inv[(q * 7 + t) * 6 + lv0] * 9.0f;
                            if (cnt == 0.0f) continue;
                            int lv = lv0 + 1;
                            c_sum += cnt; lv_sum += cnt * lv;
                            eff_sum += cnt * (t < lv ? t : lv);
                            if (t > lv) { def_sum += cnt * (t - lv); imp_sum += cnt; }
                        }
                    }
                    float p_sum = 0.0f, p_cnt = 0.0f;
                    int s0 = (q == 0) ? 0 : 3, s1 = (q == 0) ? 3 : 12;
                    for (int s = s0; s < s1; ++s) { p_sum += pools24[s * 2] * 6.0f; p_cnt += pools24[s * 2 + 1]; }
                    float* sd = after_dst + 122 + q * 8;
                    sd[0] = c_sum / proj_const::SUMMARY_SCALE[0];
                    sd[1] = lv_sum / proj_const::SUMMARY_SCALE[1];
                    sd[2] = eff_sum / proj_const::SUMMARY_SCALE[2];
                    sd[3] = def_sum / proj_const::SUMMARY_SCALE[3];
                    sd[4] = imp_sum / proj_const::SUMMARY_SCALE[4];
                    sd[5] = p_sum / proj_const::SUMMARY_SCALE[5];
                    sd[6] = p_cnt / proj_const::SUMMARY_SCALE[6];
                    sd[7] = (p_sum / (p_cnt > 1.0f ? p_cnt : 1.0f)) / proj_const::SUMMARY_SCALE[7];
                }
                after_dst[138] = before_role[138];
                after_dst[139] = 0.0f;
            }
            pos += 140;

            float* der = dst + pos;
            float coins = wallet[0] * 2000.0f;
            bool is_buy = (kind[3] > 0.0f);
            bool is_enh = (kind[2] > 0.0f);
            bool is_rst = (kind[4] > 0.0f);
            bool is_lv  = (kind[5] > 0.0f);
            int paid = static_cast<int>(std::lrint(wallet[3] * 6.0f));
            bool free_e = (wallet[2] > 0.0f);
            float rest = std::round(wallet[10] * 2.0f);
            if (is_enh && !free_e) paid = paid + 1 < 6 ? paid + 1 : 6;
            if (is_enh) free_e = false;

            float stk[6];
            for (int s = 0; s < 6; ++s) stk[s] = std::round(wallet[4 + s] * 8.0f);
            int slot = (static_cast<int>(std::lrint(nums[3] * 2.0f)) - 1) * 3 + static_cast<int>(std::lrint(nums[2] * 9.0f)) - 1;
            if (slot < 0) slot = 0; if (slot > 5) slot = 5;
            if (is_buy) stk[slot] -= 1.0f;
            if (is_rst) { for (int s = 0; s < 6; ++s) stk[s] = 0.0f; rest -= 1.0f; }

            const float INF = 1e30f;
            float cheapest = INF; int cheap_i = 0;
            float cheap_g = INF, cheap_m = INF;
            for (int s = 0; s < 6; ++s) {
                if (stk[s] > 0.0f) {
                    float pr = proj_const::PROJ_DRINK_PRICES[s];
                    if (pr < cheapest) { cheapest = pr; cheap_i = s; }
                    if (s < 3 && pr < cheap_g) cheap_g = pr;
                    if (s >= 3 && pr < cheap_m) cheap_m = pr;
                }
            }
            float second = INF;
            for (int s = 0; s < 6; ++s) {
                float rem = stk[s] - ((s == cheap_i) ? 1.0f : 0.0f);
                if (rem > 0.0f && proj_const::PROJ_DRINK_PRICES[s] < second) second = proj_const::PROJ_DRINK_PRICES[s];
            }
            bool has_elig = false;
            for (int rq = 0; rq < 6 && !has_elig; ++rq)
                for (int t = 0; t < 7 && !has_elig; ++t)
                    for (int lv0 = 0; lv0 < 5; ++lv0)
                        if (post_inv[(rq * 7 + t) * 6 + lv0] > 0.0f) { has_elig = true; break; }

            float cost = has_elig ? (free_e ? 0.0f : proj_const::PROJ_PRICES[paid]) : INF;
            float next_cost = proj_const::PROJ_PRICES[free_e ? paid : (paid + 1 < 6 ? paid + 1 : 6)];
            bool in_shop = ((row[438 + 8] > 0.0f) || (source[12] > 0.0f)) && !is_lv;
            float bills[4] = {
                in_shop ? cost : INF,
                in_shop ? cheap_g : INF,
                in_shop ? cheap_m : INF,
                (in_shop && rest > 0.0f) ? 100.0f : INF
            };
            float combos[3] = {
                (in_shop && cost < 1e20f && cheapest < 1e20f) ? (cost + cheapest) : INF,
                (in_shop && cheapest < 1e20f && second < 1e20f) ? (cheapest + second) : INF,
                (in_shop && cost < 1e20f) ? (cost + next_cost) : INF
            };

            bool is_ev = (kind[6] + kind[7]) > 0.0f;
            float probs[4] = {1.0f, 0.0f, 0.0f, 0.0f};
            float wals[4] = {nums[1] * 2000.0f, nums[1] * 2000.0f, nums[1] * 2000.0f, nums[1] * 2000.0f};
            int n_br = 1;
            if (is_ev) {
                int opt = proj_const::argmax_slice(row + 860, 87);
                n_br = 4;
                for (int j = 0; j < 4; ++j) {
                    probs[j] = event_prob[opt * 4 + j];
                    wals[j] = coins + event_delta[opt * 4 + j];
                }
            }

            for (int ti = 0; ti < 16; ++ti) {
                float s0 = 0.0f, s1 = 0.0f;
                for (int j = 0; j < n_br; ++j) {
                    float pj = probs[j];
                    if (pj == 0.0f) continue;
                    if (wals[j] >= proj_const::PROJ_THRESHOLDS[ti]) s0 += pj;
                    float d = (wals[j] - proj_const::PROJ_THRESHOLDS[ti]) / 500.0f;
                    if (d < -3.0f) d = -3.0f; if (d > 3.0f) d = 3.0f;
                    s1 += pj * d;
                }
                der[ti * 2 + 0] = s0;
                der[ti * 2 + 1] = s1;
            }
            for (int bi = 0; bi < 4; ++bi) {
                bool vld = (bills[bi] < 1e20f);
                float v_sum = 0.0f, a_sum = 0.0f, d_sum = 0.0f;
                if (vld) {
                    for (int j = 0; j < n_br; ++j) {
                        float pj = probs[j];
                        if (pj == 0.0f) continue;
                        v_sum += pj;
                        if (wals[j] >= bills[bi]) a_sum += pj;
                        float d = (wals[j] - bills[bi]) / 500.0f;
                        if (d < -3.0f) d = -3.0f; if (d > 3.0f) d = 3.0f;
                        d_sum += pj * d;
                    }
                }
                der[32 + bi * 3 + 0] = v_sum;
                der[32 + bi * 3 + 1] = a_sum;
                der[32 + bi * 3 + 2] = d_sum;
            }
            for (int ci = 0; ci < 3; ++ci) {
                bool vld = (combos[ci] < 1e20f);
                float a_sum = 0.0f, d_sum = 0.0f;
                if (vld) {
                    for (int j = 0; j < n_br; ++j) {
                        float pj = probs[j];
                        if (pj == 0.0f) continue;
                        if (wals[j] >= combos[ci]) a_sum += pj;
                        float d = (wals[j] - combos[ci]) / 500.0f;
                        if (d < -3.0f) d = -3.0f; if (d > 3.0f) d = 3.0f;
                        d_sum += pj * d;
                    }
                }
                der[44 + ci * 2 + 0] = a_sum;
                der[44 + ci * 2 + 1] = d_sum;
            }
            der[50] = static_cast<float>(paid) / 6.0f;
            der[51] = free_e ? 1.0f : 0.0f;

            float h_new = row[471] * 10.0f + ((is_new && new_lv == 3) ? 1.0f : 0.0f);
            float p_flag = row[469];
            float q_flag = row[470] * ((h_new < 10.0f) ? 1.0f : 0.0f);
            float r_owned[3] = {0, 0, 0}, r_w[3] = {0, 0, 0}, rw_sum = 0.0f;
            float sel_elig = 0.0f, sel_rare = 0.0f, sel_comm = 0.0f;
            for (int r = 0; r < 3; ++r) {
                float ow = 0.0f;
                for (int q = 0; q < 2; ++q) {
                    for (int t = 0; t < 7; ++t) {
                        for (int lv0 = 0; lv0 < 6; ++lv0) {
                            float cnt = post_inv[((r * 2 + q) * 7 + t) * 6 + lv0];
                            ow += cnt;
                            if (r == selected && lv0 < 5) {
                                sel_elig += cnt;
                                if (q == 0) sel_rare += cnt; else sel_comm += cnt;
                            }
                        }
                    }
                }
                r_owned[r] = ow;
                float cut = (r == 0) ? 6.0f : 5.0f;
                float df = cut - ow;
                if (df < 0.0f) df = 0.0f; if (df > 4.0f) df = 4.0f;
                float wv = 30.0f * df - 10.0f;
                if (wv < 1.0f) wv = 1.0f; if (wv > 100.0f) wv = 100.0f;
                r_w[r] = ((r == 0) ? 4.0f : 3.0f) * wv;
                rw_sum += r_w[r];
            }
            float cnt_sel = r_owned[selected];
            float cut_sel = (selected == 0) ? 6.0f : 5.0f;
            float quota = (cnt_sel <= 1.0f) ? 0.0f : ((cnt_sel <= 3.0f) ? 0.5f : ((cnt_sel < cut_sel) ? 0.75f : 1.0f));
            float sf = is_sel ? 1.0f : 0.0f;
            der[52] = is_new ? 1.0f : 0.0f;
            der[53] = (cnt_sel / 12.0f) * sf;
            der[54] = (sel_elig / 12.0f) * sf;
            der[55] = (sel_rare / 3.0f) * sf;
            der[56] = (sel_comm / 9.0f) * sf;
            der[57] = ((old_lv < 6 && new_lv == 6) ? 1.0f : 0.0f) * sf;
            der[58] = h_new / 10.0f;
            der[59] = p_flag;
            der[60] = q_flag;
            der[61] = (r_w[selected] / 400.0f) * sf;
            der[62] = rw_sum / 1000.0f;
            der[63] = quota * sf;

            proj_const::compute_enhance_8(post_inv, row + 366, der + 64);
        }

        // 3. pure_core action MLP
        sc.ah0.resize(static_cast<size_t>(tot_P) * PR);
        sc.ah1.resize(static_cast<size_t>(tot_P) * 256);
        sc.ah2.resize(static_cast<size_t>(tot_P) * PA);
        sc.residual.resize(static_cast<size_t>(tot_P));

        run_linear(tot_P, sc.act_pkt.data(), act_proj, sc.ah0.data(), false);
        bool used_avx2_add = false;
#if STELLA_HAS_AVX2_FMA
        if (detect_cpu_caps().avx2 && detect_cpu_caps().fma) {
            add_silu_batch_avx2(tot_P, PR, sc.pure_menu_idx.data(), sc.root_proj.data(), sc.ah0.data());
            used_avx2_add = true;
        }
#endif
        if (!used_avx2_add) {
            #pragma omp parallel for schedule(static) if (tot_P >= 64)
            for (int i = 0; i < tot_P; ++i) {
                const float* rp = sc.root_proj.data() + static_cast<size_t>(sc.pure_menu_idx[i]) * PR;
                float* h = sc.ah0.data() + static_cast<size_t>(i) * PR;
                for (int d = 0; d < PR; ++d) h[d] = scalar_silu(h[d] + rp[d]);
            }
        }
        run_linear(tot_P, sc.ah0.data(), act_0, sc.ah1.data(), true);
        run_linear(tot_P, sc.ah1.data(), act_1, sc.ah2.data(), true);
        run_linear(tot_P, sc.ah2.data(), act_2, sc.residual.data(), false);

        sc.actor_q.resize(static_cast<size_t>(tot_P));
        for (int i = 0; i < tot_P; ++i) {
            if (sc.tail_term[i]) sc.base_q[i] = sc.rewards_p[i];
            else sc.base_q[i] = (sc.rewards_p[i] * 0.05f + sc.offset[sc.pure_menu_idx[i]] + sc.residual[i]) * 20.0f;
            sc.actor_q[i] = sc.base_q[i];
        }

        // 4. Tail action residual on eligible F20 roots
        if (!tail_roots.empty()) {
            int tot_t = 0;
            for (int b : tail_roots) tot_t += (pure_offsets[b + 1] - pure_offsets[b]);
            std::vector<float> t_pkt(static_cast<size_t>(tot_t) * 1249, 0.0f);
            int cur_t = 0;
            for (int b : tail_roots) {
                int p0 = pure_offsets[b], p1 = pure_offsets[b + 1];
                const float* root = pure_rows + static_cast<size_t>(p0) * 958;
                float gt[736];
                std::memset(gt, 0, sizeof(gt));
                int gpos = 0;
                std::memcpy(gt + gpos, root + 366, 24 * sizeof(float)); gpos += 24;
                std::memcpy(gt + gpos, root + 390, 48 * sizeof(float)); gpos += 48;
                std::memcpy(gt + gpos, root + 438, 10 * sizeof(float)); gpos += 10;
                std::memcpy(gt + gpos, root + 448, 5 * sizeof(float));  gpos += 5;
                std::memcpy(gt + gpos, root + 453, 3 * sizeof(float));  gpos += 3;
                std::memcpy(gt + gpos, root + 456, 13 * sizeof(float)); gpos += 13;
                std::memcpy(gt + gpos, root + 469, 3 * sizeof(float));  gpos += 3;
                std::memcpy(gt + gpos, root + 580, 28 * sizeof(float)); gpos += 28;
                std::memcpy(gt + gpos, root + 608, 29 * sizeof(float)); gpos += 29;
                std::memcpy(gt + gpos, root + 637, 87 * sizeof(float)); gpos += 87;
                std::memcpy(gt + gpos, root + 724, 2 * sizeof(float));  gpos += 2;
                std::memcpy(gt + gpos, root + 726, 3 * sizeof(float));  gpos += 3;
                std::memcpy(gt + gpos, root + 777, 32 * sizeof(float)); gpos += 32;
                std::memcpy(gt + gpos, root + 565, 8 * sizeof(float));  gpos += 8;
                std::memcpy(gt + gpos, root + 565 + 11, 4 * sizeof(float)); gpos += 4;
                for (int c = 0; c < 3; ++c) {
                    const float* cd = root + 472 + c * 31;
                    gt[gpos++] = cd[0]; gt[gpos++] = cd[1];
                    std::memcpy(gt + gpos, cd + 5, 26 * sizeof(float)); gpos += 26;
                    gt[gpos++] = cd[2];
                }
                int node = static_cast<int>(std::lrint(root[448] * 46.0f));
                if (node < 0) node = 0; if (node > 46) node = 46;
                std::memcpy(gt + gpos, route_table.data() + node * 12, 12 * sizeof(float)); gpos += 12;
                proj_const::compute_enhance_8(sc.inv252.data() + static_cast<size_t>(b) * 252, root + 366, gt + gpos); gpos += 8;
                float* leg = gt + gpos;
                for (int pi = p0; pi < p1; ++pi) {
                    const float* pr = pure_rows + static_cast<size_t>(pi) * 958;
                    const float* pk = pr + 809;
                    const float* pn = pr + 823;
                    float price = std::round(pn[0] * 740.0f);
                    int q_idx = -1;
                    for (int qi = 0; qi < 15; ++qi) if (price == proj_const::QUOTE_PRICES[qi]) { q_idx = qi; break; }
                    if (q_idx >= 0) {
                        for (int ki = 0; ki < 14; ++ki) if (pk[ki] != 0.0f) leg[ki * 15 + q_idx] += pk[ki] / 12.0f;
                        if (pk[3] != 0.0f) {
                            int d_t = static_cast<int>(std::lrint(pn[3] * 2.0f)) - 1;
                            if (d_t < 0) d_t = 0; if (d_t > 1) d_t = 1;
                            leg[210 + d_t * 15 + q_idx] += pk[3] / 12.0f;
                        }
                    }
                    for (int oi = 0; oi < 87; ++oi) leg[240 + oi] += pr[860 + oi];
                    if (pk[0] != 0.0f) {
                        int sl = static_cast<int>(std::lrint(pn[2] * 9.0f)) - 1;
                        if (sl < 0) sl = 0; if (sl > 2) sl = 2;
                        leg[327 + sl] += pk[0];
                    }
                }
                for (int pi = p0; pi < p1; ++pi) {
                    float* td = t_pkt.data() + static_cast<size_t>(cur_t++) * 1249;
                    std::memcpy(td, gt, 736 * sizeof(float));
                    const float* pr = pure_rows + static_cast<size_t>(pi) * 958;
                    const float* pk = pr + 809;
                    const float* pn = pr + 823;
                    const float* pc = pr + 829;
                    const float* pw = pr + 456;
                    int ap = 736;
                    std::memcpy(td + ap, pk, 14 * sizeof(float)); ap += 14;
                    std::memcpy(td + ap, pn, 6 * sizeof(float)); ap += 6;
                    td[ap++] = pc[0]; td[ap++] = pc[1];
                    std::memcpy(td + ap, pc + 5, 26 * sizeof(float)); ap += 26;
                    td[ap++] = pc[2];
                    std::memcpy(td + ap, pr + 860, 87 * sizeof(float)); ap += 87;
                    std::memcpy(td + ap, pr + 947, 10 * sizeof(float)); ap += 10;
                    if (sc.tail_select[pi]) {
                        std::memcpy(td + ap, sc.roles.data() + (static_cast<size_t>(b) * 3 + sc.tail_selected[pi]) * 140, 140 * sizeof(float));
                    }
                    ap += 140;
                    std::memcpy(td + ap, sc.act_pkt.data() + static_cast<size_t>(pi) * 754 + 542, 212 * sizeof(float));
                    ap += 212;
                    bool enh = pk[2] > 0.0f, buy = pk[3] > 0.0f, rst = pk[4] > 0.0f, lv = pk[5] > 0.0f, osh = pk[13] > 0.0f;
                    bool ev = (pk[6] + pk[7]) > 0.0f;
                    bool free_e = pw[2] > 0.0f;
                    float paid = std::round(pw[3] * 6.0f);
                    paid = lv ? 0.0f : std::min(paid + ((enh && !free_e) ? 1.0f : 0.0f), 6.0f);
                    float stk[6];
                    for (int s = 0; s < 6; ++s) stk[s] = std::round(pw[4 + s] * 8.0f);
                    int sl = (static_cast<int>(std::lrint(pn[3] * 2.0f)) - 1) * 3 + static_cast<int>(std::lrint(pn[2] * 9.0f)) - 1;
                    if (sl < 0) sl = 0; if (sl > 5) sl = 5;
                    if (buy) stk[sl] -= 1.0f;
                    if (rst || osh || lv) { for (int s = 0; s < 6; ++s) stk[s] = 0.0f; }
                    int opt = proj_const::argmax_slice(pr + 860, 87);
                    float dmin = 1e30f, dmax = -1e30f, ev_delta = 0.0f;
                    for (int j = 0; j < 4; ++j) {
                        float pj = event_prob[opt * 4 + j];
                        float dj = event_delta[opt * 4 + j];
                        if (pj > 0.0f) {
                            if (dj < dmin) dmin = dj;
                            if (dj > dmax) dmax = dj;
                            ev_delta += pj * dj;
                        }
                    }
                    bool det = (dmin == dmax);
                    float c_val = ev ? (det ? (pw[0] * 2000.0f + ev_delta) : 0.0f) : (pn[1] * 2000.0f);
                    td[ap++] = c_val / 2000.0f;
                    td[ap++] = std::copysign(std::log1p(std::fabs(c_val)), c_val) / 10.0f;
                    td[ap++] = (free_e && !enh) ? 1.0f : 0.0f;
                    td[ap++] = paid / 6.0f;
                    for (int s = 0; s < 6; ++s) td[ap++] = stk[s] / 8.0f;
                    td[ap++] = pw[10] - (rst ? 0.5f : 0.0f);
                    td[ap++] = (rst || osh || lv) ? 0.0f : pw[11];
                    td[ap++] = (!ev || det) ? 1.0f : 0.0f;
                    td[ap++] = (!rst && !osh) ? 1.0f : 0.0f;
                    td[ap++] = sc.base_q[pi] * 0.05f;
                }
            }
            std::vector<float> th(static_cast<size_t>(tot_t) * TH), tc(static_cast<size_t>(tot_t));
            run_linear(tot_t, t_pkt.data(), tail_h, th.data(), true);
            run_linear(tot_t, th.data(), tail_o, tc.data(), false);
            cur_t = 0;
            for (int b : tail_roots) {
                for (int pi = pure_offsets[b]; pi < pure_offsets[b + 1]; ++pi) {
                    if (!sc.tail_term[pi]) sc.actor_q[pi] = sc.base_q[pi] + tc[cur_t];
                    ++cur_t;
                }
            }
        }

        // 5. Joint action trunk [tot_A, W] with automatic cond_action_dim alignment (68/76/80)
        sc.act_menu_idx.resize(static_cast<size_t>(tot_A));
        for (int b = 0; b < B; ++b) {
            for (int a = act_offsets[b]; a < act_offsets[b + 1]; ++a) sc.act_menu_idx[a] = b;
        }
        const int A_IN_DIM = W + PA + 2 + CA;
        const int copy_ca = std::min(in_ca_dim, CA);
        sc.a_in.assign(static_cast<size_t>(tot_A) * A_IN_DIM, 0.0f);
        sc.gathered_q.assign(static_cast<size_t>(tot_A), 0.0f);
        sc.pure_sum_b.assign(static_cast<size_t>(B), 0.0);
        sc.pure_cnt_b.assign(static_cast<size_t>(B), 0);

        for (int a = 0; a < tot_A; ++a) {
            int b = sc.act_menu_idx[a];
            int64_t jp = joint_to_pure[a];
            int p_cnt = pure_offsets[b + 1] - pure_offsets[b];
            float* dst = sc.a_in.data() + static_cast<size_t>(a) * A_IN_DIM;
            std::memcpy(dst, sc.r_cur.data() + static_cast<size_t>(b) * W, static_cast<size_t>(W) * sizeof(float));
            if (jp >= 0 && jp < p_cnt) {
                int gp = pure_offsets[b] + static_cast<int>(jp);
                float gq = sc.actor_q[gp];
                sc.gathered_q[a] = gq;
                sc.pure_sum_b[b] += gq;
                sc.pure_cnt_b[b] += 1;
                std::memcpy(dst + W, sc.ah2.data() + static_cast<size_t>(gp) * PA, static_cast<size_t>(PA) * sizeof(float));
                dst[W + PA] = gq * 0.05f;
                dst[W + PA + 1] = 1.0f;
            }
            std::memcpy(dst + W + PA + 2, cond_actions + static_cast<size_t>(a) * in_ca_dim, static_cast<size_t>(copy_ca) * sizeof(float));
        }

        sc.a_tmp.resize(static_cast<size_t>(tot_A) * W);
        sc.a_cur.resize(static_cast<size_t>(tot_A) * W);
        sc.a_h.resize(static_cast<size_t>(tot_A) * W);
        sc.a_ff.resize(static_cast<size_t>(tot_A) * W * 2);

        run_linear(tot_A, sc.a_in.data(), act_in0, sc.a_tmp.data(), true);
        run_linear(tot_A, sc.a_tmp.data(), act_in2, sc.a_cur.data(), false);

        for (int bi = 0; bi < cfg.action_blocks; ++bi) {
            run_linear(n_cond, sc.cond4.data(), ab[bi].film, sc.film_gb.data(), false);
            for (int i = 0; i < n_cond; ++i) {
                for (int d = 0; d < W; ++d) {
                    sc.film_gs[static_cast<size_t>(i) * W + d] = 1.0f + std::tanh(sc.film_gb[static_cast<size_t>(i) * W * 2 + d]);
                    sc.film_bt[static_cast<size_t>(i) * W + d] = sc.film_gb[static_cast<size_t>(i) * W * 2 + W + d];
                }
            }
            layernorm_film(tot_A, W, sc.a_cur.data(), ab[bi].nw.data(), ab[bi].nb.data(),
                           sc.film_gs.data(), sc.film_bt.data(), true, cond_const, sc.act_menu_idx.data(), sc.a_h.data());
            run_linear(tot_A, sc.a_h.data(), ab[bi].fc1, sc.a_ff.data(), true);
            run_linear(tot_A, sc.a_ff.data(), ab[bi].fc2, sc.a_tmp.data(), false, sc.a_cur.data());
            std::swap(sc.a_cur, sc.a_tmp);
        }
        layernorm_film(tot_A, W, sc.a_cur.data(), act_nw.data(), act_nb.data(),
                       nullptr, nullptr, false, true, nullptr, sc.a_tmp.data());
        std::swap(sc.a_cur, sc.a_tmp);

        // 6. Q advantage head (+ optional v4 dual-stage gated residual)
        sc.qh_out.resize(static_cast<size_t>(tot_A) * HH);
        sc.raw_delta.resize(static_cast<size_t>(tot_A));
        run_linear(tot_A, sc.a_cur.data(), qh, sc.qh_out.data(), true);
        run_linear(tot_A, sc.qh_out.data(), qo, sc.raw_delta.data(), false);
        if (cfg.dual_stage_head != 0) {
            const int SG = cfg.stage_gate_dim > 0 ? cfg.stage_gate_dim : 64;
            sc.sg_h.resize(static_cast<size_t>(B) * SG);
            sc.sg_logit.resize(static_cast<size_t>(B));
            sc.g_b.resize(static_cast<size_t>(B));
            run_linear(B, sc.r_cur.data(), sg0, sc.sg_h.data(), true);
            run_linear(B, sc.sg_h.data(), sg2, sc.sg_logit.data(), false);
            for (int b = 0; b < B; ++b) {
                sc.g_b[b] = scalar_sigmoid(sc.sg_logit[b]);
            }

            sc.eh_out.resize(static_cast<size_t>(tot_A) * HH);
            sc.raw_early.resize(static_cast<size_t>(tot_A));
            run_linear(tot_A, sc.a_cur.data(), eh, sc.eh_out.data(), true);
            run_linear(tot_A, sc.eh_out.data(), eo, sc.raw_early.data(), false);

            sc.lh_out.resize(static_cast<size_t>(tot_A) * HH);
            sc.raw_late.resize(static_cast<size_t>(tot_A));
            run_linear(tot_A, sc.a_cur.data(), lh, sc.lh_out.data(), true);
            run_linear(tot_A, sc.lh_out.data(), lo, sc.raw_late.data(), false);

            for (int a = 0; a < tot_A; ++a) {
                float g = sc.g_b[sc.act_menu_idx[a]];
                sc.raw_delta[a] += g * sc.raw_early[a] + (1.0f - g) * sc.raw_late[a];
            }
        }

        if (rollout_only) {
            for (int b = 0; b < B; ++b) {
                float base_q_b = (sc.pure_cnt_b[b] > 0) ? static_cast<float>(sc.pure_sum_b[b] / sc.pure_cnt_b[b]) : 0.0f;
                int p_cnt = pure_offsets[b + 1] - pure_offsets[b];
                int a0 = act_offsets[b], a1 = act_offsets[b + 1];
                int best_i = 0;
                float best_s = -1e30f;
                for (int a = a0; a < a1; ++a) {
                    int64_t jp = joint_to_pure[a];
                    float aq = (jp >= 0 && jp < p_cnt) ? sc.gathered_q[a] : (base_q_b - 0.5f);
                    float s = cfg.eff_scale * aq + sc.raw_delta[a];
                    if (out.out_scores) out.out_scores[a] = s;
                    if (s > best_s) { best_s = s; best_i = a - a0; }
                }
                if (out.out_chosen) out.out_chosen[b] = best_i;
            }
            return;
        }

        // 7. Full Dueling output + optional probability heads
        std::vector<float> v_state_local(static_cast<size_t>(B));
        float* v_ptr = out.out_v_state ? out.out_v_state : v_state_local.data();
        sc.sv_h.resize(static_cast<size_t>(B) * HH);
        run_linear(B, sc.r_cur.data(), sv0, sc.sv_h.data(), true);
        run_linear(B, sc.sv_h.data(), sv2, v_ptr, false);

        sc.anchor_q.resize(static_cast<size_t>(tot_A));
        sc.anchor_sum_b.assign(static_cast<size_t>(B), 0.0);
        sc.delta_sum_b.assign(static_cast<size_t>(B), 0.0);
        for (int b = 0; b < B; ++b) {
            float base_q_b = (sc.pure_cnt_b[b] > 0) ? static_cast<float>(sc.pure_sum_b[b] / sc.pure_cnt_b[b]) : 0.0f;
            int p_cnt = pure_offsets[b + 1] - pure_offsets[b];
            int a0 = act_offsets[b], a1 = act_offsets[b + 1];
            double asum = 0.0, dsum = 0.0;
            for (int a = a0; a < a1; ++a) {
                int64_t jp = joint_to_pure[a];
                float aq = (jp >= 0 && jp < p_cnt) ? sc.gathered_q[a] : (base_q_b - 0.5f);
                sc.anchor_q[a] = aq;
                asum += aq;
                dsum += sc.raw_delta[a];
            }
            int cnt = std::max(1, a1 - a0);
            float amean = static_cast<float>(asum / cnt);
            float dmean = static_cast<float>(dsum / cnt);
            int best_i = 0;
            float best_q = -1e30f;
            for (int a = a0; a < a1; ++a) {
                float adv_a = sc.anchor_q[a] - amean;
                float adv_d = sc.raw_delta[a] - dmean;
                float qt = v_ptr[b] + cfg.eff_scale * adv_a + adv_d;
                if (out.out_adv_delta) out.out_adv_delta[a] = adv_d;
                if (out.out_scores) out.out_scores[a] = qt;
                if (qt > best_q) { best_q = qt; best_i = a - a0; }
            }
            if (out.out_chosen) out.out_chosen[b] = best_i;
        }

        if (out.out_state_probs) {
            sc.sp_h.resize(static_cast<size_t>(B) * HH);
            sc.sp_logits.resize(static_cast<size_t>(B) * 3);
            run_linear(B, sc.r_cur.data(), sp0, sc.sp_h.data(), true);
            run_linear(B, sc.sp_h.data(), sp2, sc.sp_logits.data(), false);
            for (int i = 0; i < B * 3; ++i) out.out_state_probs[i] = scalar_sigmoid(sc.sp_logits[i]);
        }
        if (out.out_action_probs) {
            sc.ap_h.resize(static_cast<size_t>(tot_A) * HH);
            sc.ap_logits.resize(static_cast<size_t>(tot_A) * 3);
            run_linear(tot_A, sc.a_cur.data(), ap0, sc.ap_h.data(), true);
            run_linear(tot_A, sc.ap_h.data(), ap2, sc.ap_logits.data(), false);
            for (int i = 0; i < tot_A * 3; ++i) out.out_action_probs[i] = scalar_sigmoid(sc.ap_logits[i]);
        }
    }
};

// ============================================================================
// 7. Pure In-C++ Fused Rollout Loop (Zero Python/ctypes Crossing!)
// ============================================================================
// Callbacks supplied directly by stella_sim_native.cpp:
//   is_done_fn(int env_idx) -> bool
//   act_count_fn(int env_idx) -> int
//   pure_count_fn(int env_idx) -> int (emitted pure rows >= 1)
//   encode_one_fn(int env_idx, float* cs160, float* ca_rows, float* pure_rows, int64_t* j2p)
//   step_one_fn(int env_idx, int chosen_idx) -> bool
//   eval_term_fn(int env_idx, double& out_reward, float& out_grad, int32_t& out_m6, int32_t& out_c1)

template <
    typename IsDoneFn,
    typename ActCountFn,
    typename PureCountFn,
    typename EncodeOneFn,
    typename StepOneFn,
    typename EvalTermFn
>
inline RolloutSummaryC rollout_to_end_fused(
    int B,
    const StellaNNModel& model,
    int max_steps,             // <= 0 means run to END
    double deadline_ms,        // <= 0.0 means no wall-clock limit
    int num_threads,           // <= 0 means keep current OpenMP setting
    bool return_leaf_val,      // if truncated/timed out, evaluate remaining active envs with state_val/state_prob
    double* out_values,        // [B] terminal reward (or leaf V(s) if active & return_leaf_val)
    float* out_grad_probs,     // [B] 0.0/1.0 terminal graduated (or leaf P_grad if active & return_leaf_val)
    uint8_t* out_done_mask,    // [B] 1=reached END, 0=truncated/timed_out
    IsDoneFn&& is_done_fn,
    ActCountFn&& act_count_fn,
    PureCountFn&& pure_count_fn,
    EncodeOneFn&& encode_one_fn,
    StepOneFn&& step_one_fn,
    EvalTermFn&& eval_term_fn,
    float* out_leaf_state_probs_3 = nullptr  // [B * 3] optional [P_grad, P_must6, P_conc1] for leaf eval
) {
    RolloutSummaryC summary;
    if (B <= 0) return summary;

#if defined(_OPENMP)
    int prev_threads = omp_get_max_threads();
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif

    const auto t_start = std::chrono::steady_clock::now();
    auto elapsed_ms_now = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    };

    ForwardScratch sc;
    std::vector<int32_t> nn_envs;
    std::vector<int32_t> act_offsets;
    std::vector<int32_t> pure_offsets;
    std::vector<float> cond_state;
    std::vector<float> cond_actions;
    std::vector<float> pure_rows;
    std::vector<int64_t> j2p;
    std::vector<int32_t> chosen;
    nn_envs.reserve(static_cast<size_t>(B));

    double step_ema_ms = 0.0;
    const int step_cap = (max_steps > 0) ? max_steps : 1600;

    const double deadline_margin = return_leaf_val ? 1.35 : 1.15;
    for (int step = 0; step < step_cap; ++step) {
        if (deadline_ms > 0.0) {
            double el = elapsed_ms_now();
            if (el >= deadline_ms || (step_ema_ms > 0.0 && el + step_ema_ms * deadline_margin >= deadline_ms)) {
                summary.timed_out = 1;
                break;
            }
        }

        // First drain consecutive trivial 1-action menus without invoking NN
        nn_envs.clear();
        bool any_active = false;
        for (int i = 0; i < B; ++i) {
            int t_guard = 0;
            while (!is_done_fn(i) && act_count_fn(i) <= 1 && t_guard++ < 64) {
                step_one_fn(i, 0);
                summary.trivial_steps += 1;
            }
            if (!is_done_fn(i)) {
                any_active = true;
                nn_envs.push_back(i);
            }
        }
        if (!any_active) break;
        if (nn_envs.empty()) {
            summary.steps_executed += 1;
            continue;
        }

        auto t_step0 = std::chrono::steady_clock::now();
        int n_nn = static_cast<int>(nn_envs.size());
        act_offsets.resize(static_cast<size_t>(n_nn) + 1);
        pure_offsets.resize(static_cast<size_t>(n_nn) + 1);
        act_offsets[0] = 0;
        pure_offsets[0] = 0;
        for (int k = 0; k < n_nn; ++k) {
            int ei = nn_envs[k];
            act_offsets[k + 1] = act_offsets[k] + act_count_fn(ei);
            pure_offsets[k + 1] = pure_offsets[k] + pure_count_fn(ei);
        }
        int tot_A = act_offsets[n_nn];
        int tot_P = pure_offsets[n_nn];

        cond_state.resize(static_cast<size_t>(n_nn) * SIM_COND_STATE_DIM);
        cond_actions.resize(static_cast<size_t>(tot_A) * SIM_COND_ACTION_DIM);
        pure_rows.resize(static_cast<size_t>(tot_P) * 958);
        j2p.resize(static_cast<size_t>(tot_A));
        chosen.resize(static_cast<size_t>(n_nn));

        for (int k = 0; k < n_nn; ++k) {
            encode_one_fn(
                nn_envs[k],
                cond_state.data() + static_cast<size_t>(k) * SIM_COND_STATE_DIM,
                cond_actions.data() + static_cast<size_t>(act_offsets[k]) * SIM_COND_ACTION_DIM,
                pure_rows.data() + static_cast<size_t>(pure_offsets[k]) * 958,
                j2p.data() + act_offsets[k]
            );
        }

        ForwardOutputView out_view;
        out_view.out_chosen = chosen.data();
        model.forward_batch(
            n_nn,
            pure_rows.data(), pure_offsets.data(),
            cond_state.data(), SIM_COND_STATE_DIM,
            cond_actions.data(), SIM_COND_ACTION_DIM,
            j2p.data(), act_offsets.data(),
            true, out_view, sc
        );
        summary.nn_forwards += n_nn;

        for (int k = 0; k < n_nn; ++k) {
            step_one_fn(nn_envs[k], chosen[k]);
        }
        summary.steps_executed += 1;

        double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
        step_ema_ms = (step_ema_ms <= 0.0) ? dt : (0.7 * step_ema_ms + 0.3 * dt);
    }

    // Trailing trivial 1-action drain when not timed out so H-step truncated rollouts
    // landing on 1-action CONTINUE/ADVANCE settle to END or the next decision menu before leaf eval.
    if (!summary.timed_out) {
        for (int i = 0; i < B; ++i) {
            int t_guard = 0;
            while (!is_done_fn(i) && act_count_fn(i) <= 1 && t_guard++ < 64) {
                step_one_fn(i, 0);
                summary.trivial_steps += 1;
            }
        }
    }

    // Final evaluation: exact terminal eval for completed envs + optional leaf state_val for remaining active envs
    nn_envs.clear();
    int completed = 0;
    for (int i = 0; i < B; ++i) {
        if (is_done_fn(i)) {
            ++completed;
            if (out_done_mask) out_done_mask[i] = 1;
            double r = 0.0;
            float g = 0.0f;
            int32_t m6 = 0, c1 = 0;
            eval_term_fn(i, r, g, m6, c1);
            if (out_values) out_values[i] = r;
            if (out_grad_probs) out_grad_probs[i] = g;
        } else {
            if (out_done_mask) out_done_mask[i] = 0;
            nn_envs.push_back(i);
        }
    }
    summary.completed_envs = completed;

    if (!nn_envs.empty()) {
        if (return_leaf_val) {
            int n_rem = static_cast<int>(nn_envs.size());
            pure_offsets.resize(static_cast<size_t>(n_rem) + 1);
            act_offsets.resize(static_cast<size_t>(n_rem) + 1);
            pure_offsets[0] = 0;
            act_offsets[0] = 0;
            for (int k = 0; k < n_rem; ++k) {
                int ei = nn_envs[k];
                pure_offsets[k + 1] = pure_offsets[k] + pure_count_fn(ei);
                act_offsets[k + 1] = act_offsets[k] + act_count_fn(ei);
            }
            cond_state.resize(static_cast<size_t>(n_rem) * SIM_COND_STATE_DIM);
            cond_actions.resize(static_cast<size_t>(act_offsets[n_rem]) * SIM_COND_ACTION_DIM);
            pure_rows.resize(static_cast<size_t>(pure_offsets[n_rem]) * 958);
            j2p.resize(static_cast<size_t>(act_offsets[n_rem]));
            for (int k = 0; k < n_rem; ++k) {
                encode_one_fn(
                    nn_envs[k],
                    cond_state.data() + static_cast<size_t>(k) * SIM_COND_STATE_DIM,
                    cond_actions.data() + static_cast<size_t>(act_offsets[k]) * SIM_COND_ACTION_DIM,
                    pure_rows.data() + static_cast<size_t>(pure_offsets[k]) * 958,
                    j2p.data() + act_offsets[k]
                );
            }
            std::vector<float> leaf_v(static_cast<size_t>(n_rem), 0.0f);
            std::vector<float> leaf_sp(static_cast<size_t>(n_rem) * 3, 0.0f);
            model.predict_state_value_batch(
                n_rem, pure_rows.data(), pure_offsets.data(),
                cond_state.data(), SIM_COND_STATE_DIM,
                leaf_v.data(), leaf_sp.data(), sc
            );
            summary.nn_forwards += n_rem;
            for (int k = 0; k < n_rem; ++k) {
                int ei = nn_envs[k];
                if (out_values) out_values[ei] = static_cast<double>(leaf_v[k]);
                if (out_grad_probs) out_grad_probs[ei] = leaf_sp[k * 3 + 0];
                if (out_leaf_state_probs_3) {
                    out_leaf_state_probs_3[ei * 3 + 0] = leaf_sp[k * 3 + 0];
                    out_leaf_state_probs_3[ei * 3 + 1] = leaf_sp[k * 3 + 1];
                    out_leaf_state_probs_3[ei * 3 + 2] = leaf_sp[k * 3 + 2];
                }
            }
        } else {
            for (int ei : nn_envs) {
                double r = 0.0;
                float g = 0.0f;
                int32_t m6 = 0, c1 = 0;
                eval_term_fn(ei, r, g, m6, c1);
                if (out_values) out_values[ei] = r;
                if (out_grad_probs) out_grad_probs[ei] = g;
            }
        }
    }

#if defined(_OPENMP)
    if (num_threads > 0) omp_set_num_threads(prev_threads);
#endif

    summary.elapsed_ms = elapsed_ms_now();
    return summary;
}

// ============================================================================
// 8. 0.55M L3-Resident Rollout Tiny-Net (`StellaTinyNNModel`) & Fused Rollout
// ============================================================================

struct StellaTinyNNConfig {
    int32_t pure_state_dim = 809;
    int32_t pure_action_dim = 149;
    int32_t cond_state_dim = 172;
    int32_t cond_action_dim = 88;
    int32_t root_dim = 192;
    int32_t root_hidden = 256;
    int32_t root_blocks = 2;
    int32_t act_dim = 160;
    int32_t act_hidden = 256;
    int32_t act_blocks = 1;
    int32_t has_aux_head = 1;
    int32_t aux_hidden = 64;
    int32_t precision_mode = PREC_FP32;
};

struct TinyForwardScratch {
    std::vector<float> r_in, r_cur, r_tmp, r_h, r_ff, cond4, film_gb, film_gs, film_bt;
    std::vector<int> act_menu_idx;
    std::vector<float> a_in, a_cur, a_tmp, a_h, a_ff, raw_scores;
    std::vector<float> aux_h, aux_out;
};

class StellaTinyNNModel {
public:
    StellaTinyNNConfig cfg;

    // Root trunk
    LinearLayer root_in;
    std::vector<FilmBlock> rb;
    std::vector<float> root_nw, root_nb;

    // Action trunk
    LinearLayer act_in;
    std::vector<FilmBlock> ab;
    std::vector<float> act_nw, act_nb;
    LinearLayer q_out;

    // Optional aux state value/prob head: Linear(root_dim, aux_hidden) -> SiLU -> Linear(aux_hidden, 4)
    LinearLayer aux_0, aux_2;

    static size_t expected_weight_floats(const StellaTinyNNConfig& c) {
        auto lin = [](int out_d, int in_d) -> size_t {
            return static_cast<size_t>(out_d) * static_cast<size_t>(in_d) + static_cast<size_t>(out_d);
        };
        auto film_blk = [&](int dim, int hid) -> size_t {
            return static_cast<size_t>(dim) * 2 + lin(dim * 2, 4) + lin(hid, dim) + lin(dim, hid);
        };
        size_t tot = 0;
        tot += lin(c.root_dim, c.pure_state_dim + c.cond_state_dim);
        if (c.root_blocks > 0) {
            tot += static_cast<size_t>(c.root_blocks) * film_blk(c.root_dim, c.root_hidden);
        }
        tot += static_cast<size_t>(c.root_dim) * 2;

        tot += lin(c.act_dim, c.root_dim + c.pure_action_dim + 1 + c.cond_action_dim);
        if (c.act_blocks > 0) {
            tot += static_cast<size_t>(c.act_blocks) * film_blk(c.act_dim, c.act_hidden);
        }
        tot += static_cast<size_t>(c.act_dim) * 2;
        tot += lin(1, c.act_dim);

        if (c.has_aux_head != 0) {
            tot += lin(c.aux_hidden, c.root_dim) + lin(4, c.aux_hidden);
        }
        return tot;
    }

    bool load_from_flat(
        const StellaTinyNNConfig& config,
        const float* flat_weights,
        size_t n_floats
    ) {
        if (!flat_weights) return false;
        if (config.pure_state_dim <= 0 || config.pure_action_dim <= 0 ||
            config.cond_state_dim <= 0 || config.cond_action_dim <= 0 ||
            config.root_dim <= 0 || config.act_dim <= 0 ||
            config.root_blocks < 0 || config.act_blocks < 0) {
            return false;
        }
        if (n_floats != expected_weight_floats(config)) return false;

        cfg = config;
        const int PS = cfg.pure_state_dim;
        const int PA = cfg.pure_action_dim;
        const int CS = cfg.cond_state_dim;
        const int CA = cfg.cond_action_dim;
        const int RD = cfg.root_dim;
        const int RH = cfg.root_hidden;
        const int AD = cfg.act_dim;
        const int AH = cfg.act_hidden;
        const int pm = cfg.precision_mode;

        size_t cur = 0;
        auto take_vec = [&](std::vector<float>& dst, int n) {
            dst.assign(flat_weights + cur, flat_weights + cur + n);
            cur += static_cast<size_t>(n);
        };
        auto take_lin = [&](LinearLayer& L, int out_d, int in_d, bool force_fp32 = false) {
            const float* w = flat_weights + cur;
            cur += static_cast<size_t>(out_d) * static_cast<size_t>(in_d);
            const float* b = flat_weights + cur;
            cur += static_cast<size_t>(out_d);
            L.init(out_d, in_d, w, b, pm, force_fp32);
        };

        // 1. Root trunk
        take_lin(root_in, RD, PS + CS);
        rb.resize(static_cast<size_t>(cfg.root_blocks));
        for (int i = 0; i < cfg.root_blocks; ++i) {
            take_vec(rb[i].nw, RD);
            take_vec(rb[i].nb, RD);
            take_lin(rb[i].film, RD * 2, 4, true);
            take_lin(rb[i].fc1, RH, RD);
            take_lin(rb[i].fc2, RD, RH);
        }
        take_vec(root_nw, RD);
        take_vec(root_nb, RD);

        // 2. Action trunk
        take_lin(act_in, AD, RD + PA + 1 + CA);
        ab.resize(static_cast<size_t>(cfg.act_blocks));
        for (int i = 0; i < cfg.act_blocks; ++i) {
            take_vec(ab[i].nw, AD);
            take_vec(ab[i].nb, AD);
            take_lin(ab[i].film, AD * 2, 4, true);
            take_lin(ab[i].fc1, AH, AD);
            take_lin(ab[i].fc2, AD, AH);
        }
        take_vec(act_nw, AD);
        take_vec(act_nb, AD);
        take_lin(q_out, 1, AD, true);

        // 3. Optional aux head
        if (cfg.has_aux_head != 0) {
            take_lin(aux_0, cfg.aux_hidden, RD);
            take_lin(aux_2, 4, cfg.aux_hidden, true);
        }
        return cur == n_floats;
    }

    void run_root_trunk(
        int B,
        const float* pure_rows,
        const int32_t* pure_offsets,
        const float* cond_state,
        int in_cs_dim,
        TinyForwardScratch& sc,
        bool& out_cond_const,
        int& out_n_cond
    ) const {
        const int PS = cfg.pure_state_dim;
        const int CS = cfg.cond_state_dim;
        const int RD = cfg.root_dim;
        const int RH = cfg.root_hidden;
        const int R_IN_DIM = PS + CS;
        const int copy_cs = std::min(in_cs_dim, CS);
        const int pure_stride = PS + cfg.pure_action_dim;

        bool cond_const = true;
        for (int b = 1; b < B && cond_const; ++b) {
            const float* c0 = cond_state;
            const float* cb = cond_state + static_cast<size_t>(b) * in_cs_dim;
            if (cb[0] != c0[0] || cb[1] != c0[1] || cb[2] != c0[2] || cb[3] != c0[3]) cond_const = false;
        }
        int n_cond = cond_const ? 1 : B;
        sc.cond4.resize(static_cast<size_t>(n_cond) * 4);
        for (int i = 0; i < n_cond; ++i) {
            std::memcpy(sc.cond4.data() + static_cast<size_t>(i) * 4,
                        cond_state + static_cast<size_t>(i) * in_cs_dim,
                        4 * sizeof(float));
        }

        sc.r_in.resize(static_cast<size_t>(B) * R_IN_DIM);
        for (int b = 0; b < B; ++b) {
            float* dst = sc.r_in.data() + static_cast<size_t>(b) * R_IN_DIM;
            const float* prow = pure_rows + static_cast<size_t>(pure_offsets[b]) * pure_stride;
            std::memcpy(dst, prow, static_cast<size_t>(PS) * sizeof(float));
            std::memcpy(dst + PS, cond_state + static_cast<size_t>(b) * in_cs_dim, static_cast<size_t>(copy_cs) * sizeof(float));
            if (copy_cs < CS) {
                std::memset(dst + PS + copy_cs, 0, static_cast<size_t>(CS - copy_cs) * sizeof(float));
            }
        }

        sc.r_cur.resize(static_cast<size_t>(B) * RD);
        sc.r_tmp.resize(static_cast<size_t>(B) * RD);
        sc.r_h.resize(static_cast<size_t>(B) * RD);
        sc.r_ff.resize(static_cast<size_t>(B) * RH);
        sc.film_gb.resize(static_cast<size_t>(n_cond) * RD * 2);
        sc.film_gs.resize(static_cast<size_t>(n_cond) * RD);
        sc.film_bt.resize(static_cast<size_t>(n_cond) * RD);

        run_linear(B, sc.r_in.data(), root_in, sc.r_cur.data(), true);

        for (int bi = 0; bi < cfg.root_blocks; ++bi) {
            run_linear(n_cond, sc.cond4.data(), rb[bi].film, sc.film_gb.data(), false);
            for (int i = 0; i < n_cond; ++i) {
                for (int d = 0; d < RD; ++d) {
                    sc.film_gs[static_cast<size_t>(i) * RD + d] = 1.0f + std::tanh(sc.film_gb[static_cast<size_t>(i) * RD * 2 + d]);
                    sc.film_bt[static_cast<size_t>(i) * RD + d] = sc.film_gb[static_cast<size_t>(i) * RD * 2 + RD + d];
                }
            }
            layernorm_film(B, RD, sc.r_cur.data(), rb[bi].nw.data(), rb[bi].nb.data(),
                           sc.film_gs.data(), sc.film_bt.data(), true, cond_const, nullptr, sc.r_h.data());
            run_linear(B, sc.r_h.data(), rb[bi].fc1, sc.r_ff.data(), true);
            run_linear(B, sc.r_ff.data(), rb[bi].fc2, sc.r_tmp.data(), false, sc.r_cur.data());
            std::swap(sc.r_cur, sc.r_tmp);
        }
        layernorm_film(B, RD, sc.r_cur.data(), root_nw.data(), root_nb.data(),
                       nullptr, nullptr, false, true, nullptr, sc.r_tmp.data());
        std::swap(sc.r_cur, sc.r_tmp);

        out_cond_const = cond_const;
        out_n_cond = n_cond;
    }

    void predict_state_value_batch(
        int B,
        const float* pure_rows,
        const int32_t* pure_offsets,
        const float* cond_state,
        int in_cs_dim,
        float* out_v_state,
        float* out_state_probs,
        TinyForwardScratch& sc
    ) const {
        if (B <= 0) return;
        if (cfg.has_aux_head == 0) {
            if (out_v_state) {
                for (int b = 0; b < B; ++b) out_v_state[b] = 0.0f;
            }
            if (out_state_probs) {
                for (int i = 0; i < B * 3; ++i) out_state_probs[i] = 0.5f;
            }
            return;
        }
        bool cond_const = true;
        int n_cond = 1;
        run_root_trunk(B, pure_rows, pure_offsets, cond_state, in_cs_dim, sc, cond_const, n_cond);

        sc.aux_h.resize(static_cast<size_t>(B) * cfg.aux_hidden);
        sc.aux_out.resize(static_cast<size_t>(B) * 4);
        run_linear(B, sc.r_cur.data(), aux_0, sc.aux_h.data(), true);
        run_linear(B, sc.aux_h.data(), aux_2, sc.aux_out.data(), false);
        for (int b = 0; b < B; ++b) {
            const float* row = sc.aux_out.data() + static_cast<size_t>(b) * 4;
            if (out_v_state) out_v_state[b] = row[0];
            if (out_state_probs) {
                out_state_probs[b * 3 + 0] = scalar_sigmoid(row[1]);
                out_state_probs[b * 3 + 1] = scalar_sigmoid(row[2]);
                out_state_probs[b * 3 + 2] = scalar_sigmoid(row[3]);
            }
        }
    }

    void forward_batch(
        int B,
        const float* pure_rows,
        const int32_t* pure_offsets,
        const float* cond_state,
        int in_cs_dim,
        const float* cond_actions,
        int in_ca_dim,
        const int64_t* joint_to_pure,
        const int32_t* act_offsets,
        bool rollout_only,
        const ForwardOutputView& out,
        TinyForwardScratch& sc
    ) const {
        if (B <= 0) return;
        const int tot_A = act_offsets[B];
        const int PS = cfg.pure_state_dim;
        const int PA = cfg.pure_action_dim;
        const int CA = cfg.cond_action_dim;
        const int RD = cfg.root_dim;
        const int AD = cfg.act_dim;
        const int AH = cfg.act_hidden;
        const int pure_stride = PS + PA;

        // 1. Root trunk
        bool cond_const = true;
        int n_cond = 1;
        run_root_trunk(B, pure_rows, pure_offsets, cond_state, in_cs_dim, sc, cond_const, n_cond);

        // 2. Pack action inputs [tot_A, RD + PA + 1 + CA]
        sc.act_menu_idx.resize(static_cast<size_t>(tot_A));
        for (int b = 0; b < B; ++b) {
            for (int a = act_offsets[b]; a < act_offsets[b + 1]; ++a) sc.act_menu_idx[a] = b;
        }
        const int A_IN_DIM = RD + PA + 1 + CA;
        const int copy_ca = std::min(in_ca_dim, CA);
        sc.a_in.resize(static_cast<size_t>(tot_A) * A_IN_DIM);

        #pragma omp parallel for schedule(static) if (tot_A >= 128)
        for (int a = 0; a < tot_A; ++a) {
            int b = sc.act_menu_idx[a];
            int64_t jp = joint_to_pure[a];
            int p_cnt = pure_offsets[b + 1] - pure_offsets[b];
            float* dst = sc.a_in.data() + static_cast<size_t>(a) * A_IN_DIM;
            std::memcpy(dst, sc.r_cur.data() + static_cast<size_t>(b) * RD, static_cast<size_t>(RD) * sizeof(float));
            if (jp >= 0 && jp < p_cnt) {
                int gp = pure_offsets[b] + static_cast<int>(jp);
                const float* prow = pure_rows + static_cast<size_t>(gp) * pure_stride;
                std::memcpy(dst + RD, prow + PS, static_cast<size_t>(PA) * sizeof(float));
                dst[RD + PA] = 1.0f;
            } else {
                std::memset(dst + RD, 0, static_cast<size_t>(PA) * sizeof(float));
                dst[RD + PA] = 0.0f;
            }
            std::memcpy(dst + RD + PA + 1, cond_actions + static_cast<size_t>(a) * in_ca_dim, static_cast<size_t>(copy_ca) * sizeof(float));
            if (copy_ca < CA) {
                std::memset(dst + RD + PA + 1 + copy_ca, 0, static_cast<size_t>(CA - copy_ca) * sizeof(float));
            }
        }

        // 3. Action trunk -> raw_scores [tot_A]
        sc.a_cur.resize(static_cast<size_t>(tot_A) * AD);
        sc.a_tmp.resize(static_cast<size_t>(tot_A) * AD);
        sc.a_h.resize(static_cast<size_t>(tot_A) * AD);
        sc.a_ff.resize(static_cast<size_t>(tot_A) * AH);
        sc.raw_scores.resize(static_cast<size_t>(tot_A));

        run_linear(tot_A, sc.a_in.data(), act_in, sc.a_cur.data(), true);

        if (cfg.act_blocks > 0) {
            sc.film_gb.resize(static_cast<size_t>(n_cond) * AD * 2);
            sc.film_gs.resize(static_cast<size_t>(n_cond) * AD);
            sc.film_bt.resize(static_cast<size_t>(n_cond) * AD);
        }
        for (int bi = 0; bi < cfg.act_blocks; ++bi) {
            run_linear(n_cond, sc.cond4.data(), ab[bi].film, sc.film_gb.data(), false);
            for (int i = 0; i < n_cond; ++i) {
                for (int d = 0; d < AD; ++d) {
                    sc.film_gs[static_cast<size_t>(i) * AD + d] = 1.0f + std::tanh(sc.film_gb[static_cast<size_t>(i) * AD * 2 + d]);
                    sc.film_bt[static_cast<size_t>(i) * AD + d] = sc.film_gb[static_cast<size_t>(i) * AD * 2 + AD + d];
                }
            }
            layernorm_film(tot_A, AD, sc.a_cur.data(), ab[bi].nw.data(), ab[bi].nb.data(),
                           sc.film_gs.data(), sc.film_bt.data(), true, cond_const, sc.act_menu_idx.data(), sc.a_h.data());
            run_linear(tot_A, sc.a_h.data(), ab[bi].fc1, sc.a_ff.data(), true);
            run_linear(tot_A, sc.a_ff.data(), ab[bi].fc2, sc.a_tmp.data(), false, sc.a_cur.data());
            std::swap(sc.a_cur, sc.a_tmp);
        }
        layernorm_film(tot_A, AD, sc.a_cur.data(), act_nw.data(), act_nb.data(),
                       nullptr, nullptr, false, true, nullptr, sc.a_tmp.data());
        std::swap(sc.a_cur, sc.a_tmp);
        run_linear(tot_A, sc.a_cur.data(), q_out, sc.raw_scores.data(), false);

        if (rollout_only) {
            for (int b = 0; b < B; ++b) {
                int a0 = act_offsets[b], a1 = act_offsets[b + 1];
                int best_i = 0;
                float best_s = -1e30f;
                for (int a = a0; a < a1; ++a) {
                    float s = sc.raw_scores[a];
                    if (out.out_scores) out.out_scores[a] = s;
                    if (s > best_s) { best_s = s; best_i = a - a0; }
                }
                if (out.out_chosen) out.out_chosen[b] = best_i;
            }
            return;
        }

        // 4. Full mode: optional aux head + menu-centered advantage
        if (cfg.has_aux_head != 0) {
            sc.aux_h.resize(static_cast<size_t>(B) * cfg.aux_hidden);
            sc.aux_out.resize(static_cast<size_t>(B) * 4);
            run_linear(B, sc.r_cur.data(), aux_0, sc.aux_h.data(), true);
            run_linear(B, sc.aux_h.data(), aux_2, sc.aux_out.data(), false);
        }

        for (int b = 0; b < B; ++b) {
            float v_b = 0.0f;
            if (cfg.has_aux_head != 0) {
                const float* arow = sc.aux_out.data() + static_cast<size_t>(b) * 4;
                v_b = arow[0];
                if (out.out_v_state) out.out_v_state[b] = v_b;
                if (out.out_state_probs) {
                    out.out_state_probs[b * 3 + 0] = scalar_sigmoid(arow[1]);
                    out.out_state_probs[b * 3 + 1] = scalar_sigmoid(arow[2]);
                    out.out_state_probs[b * 3 + 2] = scalar_sigmoid(arow[3]);
                }
            } else {
                if (out.out_v_state) out.out_v_state[b] = 0.0f;
                if (out.out_state_probs) {
                    out.out_state_probs[b * 3 + 0] = 0.5f;
                    out.out_state_probs[b * 3 + 1] = 0.5f;
                    out.out_state_probs[b * 3 + 2] = 0.5f;
                }
            }

            int a0 = act_offsets[b], a1 = act_offsets[b + 1];
            double ssum = 0.0;
            for (int a = a0; a < a1; ++a) ssum += sc.raw_scores[a];
            float smean = static_cast<float>(ssum / static_cast<double>(std::max(1, a1 - a0)));
            int best_i = 0;
            float best_q = -1e30f;
            for (int a = a0; a < a1; ++a) {
                float adv = sc.raw_scores[a] - smean;
                float qv = (cfg.has_aux_head != 0) ? (v_b + adv) : sc.raw_scores[a];
                if (out.out_adv_delta) out.out_adv_delta[a] = adv;
                if (out.out_scores) out.out_scores[a] = qv;
                if (qv > best_q) { best_q = qv; best_i = a - a0; }
            }
            if (out.out_chosen) out.out_chosen[b] = best_i;
        }
    }
};

// Pure in-C++ fused rollout loop for 0.55M StellaTinyNNModel (with OpenMP-parallel encode & step)
template <
    typename IsDoneFn,
    typename ActCountFn,
    typename PureCountFn,
    typename EncodeOneFn,
    typename StepOneFn,
    typename EvalTermFn
>
inline RolloutSummaryC rollout_to_end_tiny_fused(
    int B,
    const StellaTinyNNModel& model,
    int max_steps,
    double deadline_ms,
    int num_threads,
    bool return_leaf_val,
    double* out_values,
    float* out_grad_probs,
    uint8_t* out_done_mask,
    IsDoneFn&& is_done_fn,
    ActCountFn&& act_count_fn,
    PureCountFn&& pure_count_fn,
    EncodeOneFn&& encode_one_fn,
    StepOneFn&& step_one_fn,
    EvalTermFn&& eval_term_fn,
    float* out_leaf_state_probs_3 = nullptr
) {
    RolloutSummaryC summary;
    if (B <= 0) return summary;

#if defined(_OPENMP)
    int prev_threads = omp_get_max_threads();
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif

    const auto t_start = std::chrono::steady_clock::now();
    auto elapsed_ms_now = [&]() -> double {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    };

    TinyForwardScratch sc;
    std::vector<int32_t> nn_envs;
    std::vector<int32_t> act_offsets;
    std::vector<int32_t> pure_offsets;
    std::vector<float> cond_state;
    std::vector<float> cond_actions;
    std::vector<float> pure_rows;
    std::vector<int64_t> j2p;
    std::vector<int32_t> chosen;
    nn_envs.reserve(static_cast<size_t>(B));

    double step_ema_ms = 0.0;
    const int step_cap = (max_steps > 0) ? max_steps : 1600;
    const double deadline_margin = return_leaf_val ? 1.35 : 1.15;

    for (int step = 0; step < step_cap; ++step) {
        if (deadline_ms > 0.0) {
            double el = elapsed_ms_now();
            if (el >= deadline_ms || (step_ema_ms > 0.0 && el + step_ema_ms * deadline_margin >= deadline_ms)) {
                summary.timed_out = 1;
                break;
            }
        }

        nn_envs.clear();
        bool any_active = false;
        for (int i = 0; i < B; ++i) {
            int t_guard = 0;
            while (!is_done_fn(i) && act_count_fn(i) <= 1 && t_guard++ < 64) {
                step_one_fn(i, 0);
                summary.trivial_steps += 1;
            }
            if (!is_done_fn(i)) {
                any_active = true;
                nn_envs.push_back(i);
            }
        }
        if (!any_active) break;
        if (nn_envs.empty()) {
            summary.steps_executed += 1;
            continue;
        }

        auto t_step0 = std::chrono::steady_clock::now();
        int n_nn = static_cast<int>(nn_envs.size());
        act_offsets.resize(static_cast<size_t>(n_nn) + 1);
        pure_offsets.resize(static_cast<size_t>(n_nn) + 1);
        act_offsets[0] = 0;
        pure_offsets[0] = 0;
        for (int k = 0; k < n_nn; ++k) {
            int ei = nn_envs[k];
            act_offsets[k + 1] = act_offsets[k] + act_count_fn(ei);
            pure_offsets[k + 1] = pure_offsets[k] + pure_count_fn(ei);
        }
        int tot_A = act_offsets[n_nn];
        int tot_P = pure_offsets[n_nn];

        cond_state.resize(static_cast<size_t>(n_nn) * SIM_COND_STATE_DIM);
        cond_actions.resize(static_cast<size_t>(tot_A) * SIM_COND_ACTION_DIM);
        pure_rows.resize(static_cast<size_t>(tot_P) * 958);
        j2p.resize(static_cast<size_t>(tot_A));
        chosen.resize(static_cast<size_t>(n_nn));

        #pragma omp parallel for schedule(static) if (n_nn >= 16)
        for (int k = 0; k < n_nn; ++k) {
            encode_one_fn(
                nn_envs[k],
                cond_state.data() + static_cast<size_t>(k) * SIM_COND_STATE_DIM,
                cond_actions.data() + static_cast<size_t>(act_offsets[k]) * SIM_COND_ACTION_DIM,
                pure_rows.data() + static_cast<size_t>(pure_offsets[k]) * 958,
                j2p.data() + act_offsets[k]
            );
        }

        ForwardOutputView out_view;
        out_view.out_chosen = chosen.data();
        model.forward_batch(
            n_nn,
            pure_rows.data(), pure_offsets.data(),
            cond_state.data(), SIM_COND_STATE_DIM,
            cond_actions.data(), SIM_COND_ACTION_DIM,
            j2p.data(), act_offsets.data(),
            true, out_view, sc
        );
        summary.nn_forwards += n_nn;

        #pragma omp parallel for schedule(static) if (n_nn >= 16)
        for (int k = 0; k < n_nn; ++k) {
            step_one_fn(nn_envs[k], chosen[k]);
        }
        summary.steps_executed += 1;

        double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
        step_ema_ms = (step_ema_ms <= 0.0) ? dt : (0.7 * step_ema_ms + 0.3 * dt);
    }

    if (!summary.timed_out) {
        for (int i = 0; i < B; ++i) {
            int t_guard = 0;
            while (!is_done_fn(i) && act_count_fn(i) <= 1 && t_guard++ < 64) {
                step_one_fn(i, 0);
                summary.trivial_steps += 1;
            }
        }
    }

    nn_envs.clear();
    int completed = 0;
    for (int i = 0; i < B; ++i) {
        if (is_done_fn(i)) {
            ++completed;
            if (out_done_mask) out_done_mask[i] = 1;
            double r = 0.0;
            float g = 0.0f;
            int32_t m6 = 0, c1 = 0;
            eval_term_fn(i, r, g, m6, c1);
            if (out_values) out_values[i] = r;
            if (out_grad_probs) out_grad_probs[i] = g;
        } else {
            if (out_done_mask) out_done_mask[i] = 0;
            nn_envs.push_back(i);
        }
    }
    summary.completed_envs = completed;

    if (!nn_envs.empty()) {
        if (return_leaf_val && model.cfg.has_aux_head != 0) {
            int n_rem = static_cast<int>(nn_envs.size());
            pure_offsets.resize(static_cast<size_t>(n_rem) + 1);
            act_offsets.resize(static_cast<size_t>(n_rem) + 1);
            pure_offsets[0] = 0;
            act_offsets[0] = 0;
            for (int k = 0; k < n_rem; ++k) {
                int ei = nn_envs[k];
                pure_offsets[k + 1] = pure_offsets[k] + pure_count_fn(ei);
                act_offsets[k + 1] = act_offsets[k] + act_count_fn(ei);
            }
            cond_state.resize(static_cast<size_t>(n_rem) * SIM_COND_STATE_DIM);
            cond_actions.resize(static_cast<size_t>(act_offsets[n_rem]) * SIM_COND_ACTION_DIM);
            pure_rows.resize(static_cast<size_t>(pure_offsets[n_rem]) * 958);
            j2p.resize(static_cast<size_t>(act_offsets[n_rem]));
            #pragma omp parallel for schedule(static) if (n_rem >= 16)
            for (int k = 0; k < n_rem; ++k) {
                encode_one_fn(
                    nn_envs[k],
                    cond_state.data() + static_cast<size_t>(k) * SIM_COND_STATE_DIM,
                    cond_actions.data() + static_cast<size_t>(act_offsets[k]) * SIM_COND_ACTION_DIM,
                    pure_rows.data() + static_cast<size_t>(pure_offsets[k]) * 958,
                    j2p.data() + act_offsets[k]
                );
            }
            std::vector<float> leaf_v(static_cast<size_t>(n_rem), 0.0f);
            std::vector<float> leaf_sp(static_cast<size_t>(n_rem) * 3, 0.0f);
            model.predict_state_value_batch(
                n_rem, pure_rows.data(), pure_offsets.data(),
                cond_state.data(), SIM_COND_STATE_DIM,
                leaf_v.data(), leaf_sp.data(), sc
            );
            summary.nn_forwards += n_rem;
            for (int k = 0; k < n_rem; ++k) {
                int ei = nn_envs[k];
                if (out_values) out_values[ei] = static_cast<double>(leaf_v[k]);
                if (out_grad_probs) out_grad_probs[ei] = leaf_sp[k * 3 + 0];
                if (out_leaf_state_probs_3) {
                    out_leaf_state_probs_3[ei * 3 + 0] = leaf_sp[k * 3 + 0];
                    out_leaf_state_probs_3[ei * 3 + 1] = leaf_sp[k * 3 + 1];
                    out_leaf_state_probs_3[ei * 3 + 2] = leaf_sp[k * 3 + 2];
                }
            }
        } else if (!return_leaf_val) {
            for (int ei : nn_envs) {
                double r = 0.0;
                float g = 0.0f;
                int32_t m6 = 0, c1 = 0;
                eval_term_fn(ei, r, g, m6, c1);
                if (out_values) out_values[ei] = r;
                if (out_grad_probs) out_grad_probs[ei] = g;
            }
        }
    }

#if defined(_OPENMP)
    if (num_threads > 0) omp_set_num_threads(prev_threads);
#endif

    summary.elapsed_ms = elapsed_ms_now();
    return summary;
}

}  // namespace stella_nn
