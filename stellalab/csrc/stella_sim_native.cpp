// Zero-dependency C++17 Full-Tower Batch Native Simulator for Stella Tower Lab
// (MSVC cl /O2 /std:c++17 /EHsc /LD & Linux g++ -O3 -std=c++17 -shared -fPIC compatible)
//
// Features:
//   1. Exact CPython 3.x MT19937 parity (init_by_array, getrandbits, _randbelow, sample, random)
//   2. Complete FastJointEpisode phase machine (F1..F20, forced draining, battle notes, shops, events)
//   3. Exact legal action generation & sorting (both joint world.py and pure stella_sim.py)
//   4. Fused zero-copy batch feature encoding (cond_state[B,160], cond_actions[total_A,80], pure_rows[total_P,958])
//   5. Exact terminal brew + melody optimizer & hierarchical tiered reward evaluation
//   6. Strictly zero-leakage spawn_from_public_state + flat-memcpy CRN clone_batch / clone_indices

#include "stella_sim_native.hpp"
#include "stella_nn_native.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

namespace stella_native {
namespace {

// ============================================================================
// 0. Portable bit helpers & exact 64-bit rational arithmetic
// ============================================================================

inline int bit_length_u32(uint32_t n) {
    int bits = 0;
    while (n > 0) {
        n >>= 1;
        ++bits;
    }
    return bits;
}

inline int bit_length_u64(uint64_t n) {
    int bits = 0;
    while (n > 0) {
        n >>= 1;
        ++bits;
    }
    return bits;
}

inline int64_t gcd64(int64_t a, int64_t b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a == 0 ? 1 : a;
}

struct Frac64 {
    int64_t num;
    int64_t den;

    Frac64() : num(0), den(1) {}
    Frac64(int64_t n, int64_t d) {
        if (d < 0) {
            n = -n;
            d = -d;
        }
        int64_t g = gcd64(n, d);
        num = n / g;
        den = d / g;
    }

    Frac64 operator+(const Frac64& o) const {
        int64_t g = gcd64(den, o.den);
        int64_t d1 = den / g;
        int64_t d2 = o.den / g;
        return Frac64(num * d2 + o.num * d1, d1 * o.den);
    }

    Frac64 operator*(const Frac64& o) const {
        int64_t g1 = gcd64(num, o.den);
        int64_t g2 = gcd64(o.num, den);
        return Frac64((num / g1) * (o.num / g2), (den / g2) * (o.den / g1));
    }
};

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline double clamp_d(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline int gf_to_idx(int g, int f) {
    return (g >= 5) ? 20 : (g * 4 + f);
}

inline void idx_to_gf(int idx, int& g, int& f) {
    if (idx >= 20) {
        g = 5;
        f = 0;
    } else {
        g = idx / 4;
        f = idx % 4;
    }
}

// ============================================================================
// 1. Exact CPython 3.x Mersenne Twister (random.Random parity)
// ============================================================================

struct PyMT19937 {
    static constexpr int N = 624;
    static constexpr int M = 397;
    static constexpr uint32_t MATRIX_A = 0x9908B0DFUL;
    static constexpr uint32_t UPPER_MASK = 0x80000000UL;
    static constexpr uint32_t LOWER_MASK = 0x7FFFFFFFUL;

    uint32_t mt[N];
    int index;

    void init_genrand(uint32_t s) {
        mt[0] = s;
        for (int mti = 1; mti < N; ++mti) {
            mt[mti] = 1812433253UL * (mt[mti - 1] ^ (mt[mti - 1] >> 30)) + static_cast<uint32_t>(mti);
        }
        index = N;
    }

    void init_by_array(const uint32_t* init_key, int key_length) {
        init_genrand(19650218UL);
        int i = 1;
        int j = 0;
        int k = (N > key_length ? N : key_length);
        for (; k; --k) {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525UL))
                  + init_key[j] + static_cast<uint32_t>(j);
            ++i;
            ++j;
            if (i >= N) {
                mt[0] = mt[N - 1];
                i = 1;
            }
            if (j >= key_length) j = 0;
        }
        for (k = N - 1; k; --k) {
            mt[i] = (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941UL))
                  - static_cast<uint32_t>(i);
            ++i;
            if (i >= N) {
                mt[0] = mt[N - 1];
                i = 1;
            }
        }
        mt[0] = 0x80000000UL;
    }

    void seed_u64(uint64_t s) {
        uint32_t key[2];
        if (s <= 0xFFFFFFFFULL) {
            key[0] = static_cast<uint32_t>(s);
            init_by_array(key, 1);
        } else {
            key[0] = static_cast<uint32_t>(s & 0xFFFFFFFFULL);
            key[1] = static_cast<uint32_t>(s >> 32);
            init_by_array(key, 2);
        }
    }

    uint32_t genrand_uint32() {
        static constexpr uint32_t mag01[2] = {0x0UL, MATRIX_A};
        if (index >= N) {
            int kk;
            uint32_t y;
            for (kk = 0; kk < N - M; ++kk) {
                y = (mt[kk] & UPPER_MASK) | (mt[kk + 1] & LOWER_MASK);
                mt[kk] = mt[kk + M] ^ (y >> 1) ^ mag01[y & 0x1UL];
            }
            for (; kk < N - 1; ++kk) {
                y = (mt[kk] & UPPER_MASK) | (mt[kk + 1] & LOWER_MASK);
                mt[kk] = mt[kk + (M - N)] ^ (y >> 1) ^ mag01[y & 0x1UL];
            }
            y = (mt[N - 1] & UPPER_MASK) | (mt[0] & LOWER_MASK);
            mt[N - 1] = mt[M - 1] ^ (y >> 1) ^ mag01[y & 0x1UL];
            index = 0;
        }
        uint32_t y = mt[index++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9D2C5680UL;
        y ^= (y << 15) & 0xEFC60000UL;
        y ^= (y >> 18);
        return y;
    }

    uint32_t getrandbits32(int k) {
        if (k <= 0) return 0;
        return genrand_uint32() >> (32 - k);
    }

    uint64_t getrandbits64(int k) {
        if (k <= 0) return 0;
        if (k <= 32) return static_cast<uint64_t>(genrand_uint32() >> (32 - k));
        uint32_t lo = genrand_uint32();
        uint32_t hi = genrand_uint32() >> (64 - k);
        return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    }

    uint32_t randbelow32(uint32_t n) {
        int k = bit_length_u32(n);
        uint32_t r = getrandbits32(k);
        while (r >= n) {
            r = getrandbits32(k);
        }
        return r;
    }

    uint64_t randbelow64(uint64_t n) {
        int k = bit_length_u64(n);
        uint64_t r = getrandbits64(k);
        while (r >= n) {
            r = getrandbits64(k);
        }
        return r;
    }

    int randrange(int stop) {
        return static_cast<int>(randbelow32(static_cast<uint32_t>(stop)));
    }

    int randrange(int start, int stop) {
        return start + static_cast<int>(randbelow32(static_cast<uint32_t>(stop - start)));
    }

    double random() {
        uint32_t a = genrand_uint32() >> 5;
        uint32_t b = genrand_uint32() >> 6;
        return (static_cast<double>(a) * 67108864.0 + static_cast<double>(b)) * (1.0 / 9007199254740992.0);
    }

    // Exact CPython Random.sample(range(n), k) for n <= 64
    void sample_indices(int n, int k, int* out) {
        int setsize = 21;
        if (k > 5) {
            int p4 = 1;
            while (p4 < k * 3) p4 *= 4;
            setsize += p4;
        }
        if (n <= setsize) {
            int pool[64];
            for (int i = 0; i < n; ++i) pool[i] = i;
            for (int i = 0; i < k; ++i) {
                int j = static_cast<int>(randbelow32(static_cast<uint32_t>(n - i)));
                out[i] = pool[j];
                pool[j] = pool[n - i - 1];
            }
        } else {
            uint64_t selected_mask = 0;
            for (int i = 0; i < k; ++i) {
                int j = static_cast<int>(randbelow32(static_cast<uint32_t>(n)));
                while ((selected_mask >> j) & 1ULL) {
                    j = static_cast<int>(randbelow32(static_cast<uint32_t>(n)));
                }
                selected_mask |= (1ULL << j);
                out[i] = j;
            }
        }
    }
};

inline bool bern(PyMT19937& rng, int num, int den) {
    return num >= den || (num > 0 && rng.randrange(den) < num);
}

inline int weighted_int32(PyMT19937& rng, const int32_t* w, int n) {
    int32_t total = 0;
    for (int i = 0; i < n; ++i) total += w[i];
    int32_t x = rng.randrange(total);
    for (int i = 0; i < n; ++i) {
        if (x < w[i]) return i;
        x -= w[i];
    }
    return n - 1;
}

inline int weighted_int64(PyMT19937& rng, const int64_t* w, int n) {
    int64_t total = 0;
    for (int i = 0; i < n; ++i) total += w[i];
    uint64_t x = rng.randbelow64(static_cast<uint64_t>(total));
    for (int i = 0; i < n; ++i) {
        if (x < static_cast<uint64_t>(w[i])) return i;
        x -= static_cast<uint64_t>(w[i]);
    }
    return n - 1;
}

inline int weighted_fractions(PyMT19937& rng, const Frac64* probs, int n) {
    int64_t den = 1;
    for (int i = 0; i < n; ++i) {
        den = den / gcd64(den, probs[i].den) * probs[i].den;
    }
    int64_t w[32];
    for (int i = 0; i < n; ++i) {
        w[i] = probs[i].num * (den / probs[i].den);
    }
    return weighted_int64(rng, w, n);
}

// ============================================================================
// 2. Game Constants & Tables (exact stella_sim.py / note_kernel.py parity)
// ============================================================================

constexpr int PRICES[7] = {60, 120, 180, 260, 340, 540, 740};
constexpr int DRINK_PRICES[3] = {100, 160, 200};
constexpr int POOL_LENGTHS[6] = {3, 9, 3, 9, 3, 9};
constexpr int POOL_OFFSETS[6] = {0, 3, 12, 15, 24, 27};

// ROUTE: 0=BATTLE, 1=CORE, 2=EXTRA, 3=EVENT, 4=DRAW, 5=SHOP
constexpr int ROUTE_LEN = 45;
constexpr int ROUTE_KIND[ROUTE_LEN] = {
    0, 1, 2, 3,
    0, 4, 2,
    0, 4, 5,
    0, 1, 4,
    0, 0, 1, 4,
    3, 0, 1, 2,
    0, 4, 4, 5,
    0, 1, 4,
    0, 2,
    0, 1, 4, 3,
    0, 4, 2,
    0, 4, 4, 5,
    0, 4, 4, 5
};
constexpr int ROUTE_FLOOR[ROUTE_LEN] = {
    1, 1, 1, 2,
    3, 3, 3,
    4, 4, 5,
    6, 6, 6,
    7, 8, 8, 8,
    9, 10, 10, 10,
    11, 11, 11, 12,
    13, 13, 13,
    14, 14,
    15, 15, 15, 16,
    17, 17, 17,
    18, 18, 18, 19,
    20, 20, 20, 20
};
constexpr int ROUTE_ARG[ROUTE_LEN] = {
    80, 0, 0, 0,
    80, 0, 0,
    320, 0, 1,
    700, 0, 0,
    80, 320, 0, 0,
    0, 80, 0, 0,
    320, 0, 0, 2,
    700, 0, 0,
    80, 0,
    320, 0, 0, 0,
    80, 0, 0,
    320, 0, 0, 3,
    700, 0, 0, 4
};

constexpr int BATTLE_FLOORS[14] = {1, 3, 4, 6, 7, 8, 10, 11, 13, 14, 15, 17, 18, 20};
constexpr int EARLY_FLOORS[3] = {1, 3, 4};
constexpr int32_t EARLY_WEIGHTS[3] = {2, 2, 1};
constexpr int MIDDLE_FLOORS[4] = {7, 8, 10, 11};
constexpr int32_t MIDDLE_WEIGHTS[4] = {2, 3, 3, 2};
constexpr int LATE_FLOORS[4] = {14, 15, 17, 18};
constexpr int32_t LATE_WEIGHTS[4] = {4, 4, 3, 3};

constexpr float AFFORD_THRESHOLDS[16] = {
    40.0f, 60.0f, 100.0f, 120.0f, 160.0f, 180.0f, 200.0f, 260.0f,
    340.0f, 540.0f, 740.0f, 360.0f, 620.0f, 960.0f, 1500.0f, 2240.0f
};

constexpr int NUM_OPTIONS = 87;
constexpr int OPTIONS_TABLE[NUM_OPTIONS] = {
    0,
    10101, 10102, 10103,
    10201, 10202, 10203, 10204,
    10301, 10302,
    10401, 10402, 10403,
    10501, 10502, 10503,
    10601, 10602, 10603,
    10701, 10702, 10703, 10704, 10705, 10706, 10707, 10708,
    10801, 10802, 10803, 10804, 10805, 10806, 10807, 10808, 10809,
    10901, 10902,
    11001, 11002,
    11101, 11102,
    11201, 11202,
    11301, 11302, 11303,
    11401, 11402, 11403, 11404, 11405,
    11501, 11502, 11503, 11504, 11505,
    11601, 11602, 11603, 11604, 11605,
    11701, 11702,
    11801, 11802,
    11901, 11902,
    12001, 12002,
    12101, 12102,
    12201, 12202,
    12301, 12302,
    12401, 12402,
    12501, 12502, 12503,
    12601, 12602,
    12701, 12702,
    12801, 12802
};

inline int find_option_index(int oid) {
    const int* it = std::lower_bound(OPTIONS_TABLE, OPTIONS_TABLE + NUM_OPTIONS, oid);
    if (it != OPTIONS_TABLE + NUM_OPTIONS && *it == oid) {
        return static_cast<int>(it - OPTIONS_TABLE);
    }
    return -1;
}

// Event ordinary weights for eid = 101..128
constexpr int32_t EVENT_WEIGHTS[28] = {
    10,  6, 60,  4,  0,  4, 40, 20,  8,  4,
     8,  8,  3, 20, 10,  3, 60,  8,  3, 20,
     8,  3,  8,  8,  4,  8, 40,  4
};

// Number of nonzero options in EVENT_DATA[eid][2] for eid = 101..128
constexpr int EVENT_NUM_NONZERO_OPTS[28] = {
    3, 4, 2, 3, 3, 3, 8, 9, 2, 2,
    2, 2, 3, 5, 5, 5, 2, 2, 2, 2,
    2, 2, 2, 2, 3, 2, 2, 2
};

struct EventOutcome {
    int n;
    int d;
    int delta;
    int rarity;  // 0=none, 1=regular, 2=common, 3=rare
    int scope;   // -1=none, 0=party, 1=main, 2=support_random
};

int get_event_outcomes(int oid, EventOutcome out[4]) {
    switch (oid) {
        case 10101: out[0] = {1, 1, -100, 2, 0}; return 1;
        case 10102: out[0] = {1, 1, -120, 1, 0}; return 1;
        case 10103: out[0] = {1, 1, 30, 0, -1}; return 1;
        case 10201: out[0] = {1, 1, -120, 1, 2}; return 1;
        case 10202: out[0] = {1, 1, -160, 1, 1}; return 1;
        case 10203: out[0] = {1, 1, -200, 3, 0}; return 1;
        case 10204: out[0] = {1, 1, 30, 0, -1}; return 1;
        case 10301: out[0] = {1, 1, 150, 0, -1}; return 1;
        case 10302: out[0] = {1, 1, 30, 0, -1}; return 1;
        case 10401: out[0] = {1, 1, 0, 3, 0}; return 1;
        case 10402: out[0] = {1, 1, -200, 3, 0}; return 1;
        case 10403: out[0] = {1, 1, 30, 0, -1}; return 1;
        case 10501:
            out[0] = {1, 2, 200, 0, -1};
            out[1] = {1, 2, -100, 0, -1};
            return 2;
        case 10502:
            out[0] = {200, 389, 650, 0, -1};
            out[1] = {189, 389, -200, 0, -1};
            return 2;
        case 10503: out[0] = {1, 1, 30, 0, -1}; return 1;
        case 10601:
            out[0] = {1, 2, 0, 3, 0};
            out[1] = {1, 2, 0, 0, -1};
            return 2;
        case 10602: out[0] = {1, 1, 0, 2, 0}; return 1;
        case 10603: out[0] = {1, 1, 30, 0, -1}; return 1;
        case 10801: case 10802: case 10803: case 10804: case 10805: case 10806: case 10807:
            out[0] = {1, 1, -140, 0, -1}; return 1;
        case 10808: out[0] = {1, 1, -90, 0, -1}; return 1;
        case 10809: out[0] = {1, 1, 30, 0, -1}; return 1;
        case 10901:
            out[0] = {1, 2, 100, 0, -1};
            out[1] = {1, 2, 0, 2, 0};
            return 2;
        case 10902: out[0] = {1, 1, -120, 1, 0}; return 1;
        case 11001:
            out[0] = {1, 2, 120, 0, -1};
            out[1] = {1, 2, 0, 3, 0};
            return 2;
        case 11002: out[0] = {1, 1, -160, 3, 0}; return 1;
        case 11102: out[0] = {1, 1, 0, 2, 0}; return 1;
        case 11202: out[0] = {1, 1, 0, 1, 0}; return 1;
        case 11302: out[0] = {1, 1, 0, 1, 0}; return 1;
        case 11303: out[0] = {1, 1, 0, 3, 0}; return 1;
        case 11503: out[0] = {1, 1, 0, 1, 0}; return 1;
        case 11603: out[0] = {1, 1, 0, 3, 0}; return 1;
        case 11701:
            out[0] = {1, 4, 100, 0, -1};
            out[1] = {1, 4, -100, 0, -1};
            out[2] = {1, 2, 0, 0, -1};
            return 3;
        case 11702: out[0] = {1, 1, 30, 0, -1}; return 1;
        case 11801:
            out[0] = {1, 3, 100, 0, -1};
            out[1] = {1, 3, -100, 0, -1};
            out[2] = {1, 6, 0, 0, -1};
            out[3] = {1, 6, 0, 1, 0};
            return 4;
        case 11802: out[0] = {1, 1, 30, 0, -1}; return 1;
        case 11901:
            out[0] = {1, 3, 120, 0, -1};
            out[1] = {1, 3, -120, 0, -1};
            out[2] = {1, 3, 0, 3, 0};
            return 3;
        case 11902: out[0] = {1, 1, 30, 0, -1}; return 1;
        case 12001: out[0] = {1, 1, -50, 0, -1}; return 1;
        case 12101: out[0] = {1, 1, -100, 1, 0}; return 1;
        case 12102:
            out[0] = {1, 2, 0, 0, -1};
            out[1] = {1, 2, 0, 1, 0};
            return 2;
        case 12201: out[0] = {1, 1, -180, 3, 0}; return 1;
        case 12202:
            out[0] = {1, 2, 0, 0, -1};
            out[1] = {1, 2, 0, 3, 0};
            return 2;
        case 12301: out[0] = {1, 1, -50, 0, -1}; return 1;
        case 12302: out[0] = {1, 1, 0, 1, 0}; return 1;
        case 12401:
            out[0] = {1, 3, 0, 1, 0};
            out[1] = {2, 3, 0, 0, -1};
            return 2;
        case 12402: out[0] = {1, 1, 30, 0, -1}; return 1;
        case 12501:
            out[0] = {1, 3, 0, 2, 0};
            out[1] = {2, 3, 0, 0, -1};
            return 2;
        case 12502:
            out[0] = {1, 3, 0, 3, 0};
            out[1] = {2, 3, 0, 0, -1};
            return 2;
        case 12503: out[0] = {1, 1, 30, 0, -1}; return 1;
        case 12601: out[0] = {1, 1, 0, 2, 2}; return 1;
        case 12701: out[0] = {1, 1, 0, 1, 2}; return 1;
        case 12801: out[0] = {1, 1, 0, 3, 2}; return 1;
        case 12802: out[0] = {1, 1, 30, 0, -1}; return 1;
        default:
            out[0] = {1, 1, 0, 0, -1};
            return 1;
    }
}

int get_event_option_cost(int oid) {
    switch (oid) {
        case 10101: return 100;
        case 10102: return 120;
        case 10201: return 120;
        case 10202: return 160;
        case 10203: return 200;
        case 10402: return 200;
        case 10801: case 10802: case 10803: case 10804: case 10805: case 10806: case 10807:
            return 140;
        case 10808: return 90;
        case 10902: return 120;
        case 11002: return 160;
        case 12001: return 50;
        case 12101: return 100;
        case 12201: return 180;
        case 12301: return 50;
        default: return 0;
    }
}

// Predictive option IDs in EVENT_DATA[eid][1] for pure legal_actions
int get_event_predictive_opts(int eid, int out[6]) {
    switch (eid) {
        case 101: out[0]=10101; out[1]=10102; out[2]=10103; out[3]=0; return 4;
        case 102: out[0]=10201; out[1]=10202; out[2]=10203; out[3]=10204; out[4]=0; return 5;
        case 103: out[0]=10301; out[1]=10302; out[2]=0; return 3;
        case 104: out[0]=10401; out[1]=10402; out[2]=10403; out[3]=0; return 4;
        case 105: out[0]=10501; out[1]=10502; out[2]=10503; out[3]=0; return 4;
        case 106: out[0]=10601; out[1]=10602; out[2]=10603; out[3]=0; return 4;
        case 107: out[0]=0; return 1;
        case 108: out[0]=10809; out[1]=0; return 2;
        case 109: out[0]=10901; out[1]=10902; out[2]=0; return 3;
        case 110: out[0]=11001; out[1]=11002; out[2]=0; return 3;
        case 111: out[0]=11101; out[1]=11102; out[2]=0; return 3;
        case 112: out[0]=11201; out[1]=11202; out[2]=0; return 3;
        case 113: out[0]=11301; out[1]=11302; out[2]=11303; out[3]=0; return 4;
        case 114: out[0]=11403; out[1]=0; return 2;
        case 115: out[0]=11503; out[1]=0; return 2;
        case 116: out[0]=11603; out[1]=0; return 2;
        case 117: out[0]=11701; out[1]=11702; out[2]=0; return 3;
        case 118: out[0]=11801; out[1]=11802; out[2]=0; return 3;
        case 119: out[0]=11901; out[1]=11902; out[2]=0; return 3;
        case 120: out[0]=12001; out[1]=12002; out[2]=0; return 3;
        case 121: out[0]=12101; out[1]=12102; out[2]=0; return 3;
        case 122: out[0]=12201; out[1]=12202; out[2]=0; return 3;
        case 123: out[0]=12301; out[1]=12302; out[2]=0; return 3;
        case 124: out[0]=12401; out[1]=12402; out[2]=0; return 3;
        case 125: out[0]=12501; out[1]=12502; out[2]=12503; out[3]=0; return 4;
        case 126: out[0]=12601; out[1]=12602; out[2]=0; return 3;
        case 127: out[0]=12701; out[1]=12702; out[2]=0; return 3;
        case 128: out[0]=12801; out[1]=12802; out[2]=0; return 3;
        default: out[0]=0; return 1;
    }
}

// DOMINANCE pairs (winner, loser) for pure legal_actions
int get_event_dominance(int eid, int winners[2], int losers[2]) {
    switch (eid) {
        case 101: winners[0]=10103; losers[0]=0; return 1;
        case 102: winners[0]=10204; losers[0]=0; return 1;
        case 103: winners[0]=10301; losers[0]=0; winners[1]=10301; losers[1]=10302; return 2;
        case 104: winners[0]=10403; losers[0]=0; winners[1]=10401; losers[1]=10402; return 2;
        case 105: winners[0]=10503; losers[0]=0; return 1;
        case 106: winners[0]=10603; losers[0]=0; return 1;
        case 108: winners[0]=10809; losers[0]=0; return 1;
        case 111: winners[0]=11101; losers[0]=0; return 1;
        case 112: winners[0]=11201; losers[0]=0; return 1;
        case 113: winners[0]=11301; losers[0]=0; return 1;
        case 114: winners[0]=11403; losers[0]=0; return 1;
        case 117: winners[0]=11702; losers[0]=0; return 1;
        case 118: winners[0]=11802; losers[0]=0; return 1;
        case 119: winners[0]=11902; losers[0]=0; return 1;
        case 120: winners[0]=12002; losers[0]=0; return 1;
        case 124: winners[0]=12402; losers[0]=0; return 1;
        case 125: winners[0]=12503; losers[0]=0; return 1;
        case 126: winners[0]=12602; losers[0]=0; return 1;
        case 127: winners[0]=12702; losers[0]=0; return 1;
        case 128: winners[0]=12802; losers[0]=0; return 1;
        default: return 0;
    }
}

// ============================================================================
// 3. Precomputed exact _coin_paths table (exact Fraction parity with stella_sim)
// ============================================================================

// Lexicographic order of phase strings in stella_sim._coin_paths:
// "CORE" < "DRAW" < "END" < "EVENT_DRAW" < "SHOP_UNSEEN"
inline int phase_lex_rank(int phase_id) {
    switch (phase_id) {
        case PHASE_CORE: return 0;
        case PHASE_DRAW: return 1;
        case PHASE_END: return 2;
        case PHASE_EVENT_DRAW: return 3;
        case PHASE_SHOP_UNSEEN: return 4;
        default: return 5;
    }
}

struct CoinPathDesc {
    int32_t node;
    int32_t floor;
    int32_t k;
    int32_t phase;
    int32_t money;
    int32_t shop;

    bool operator==(const CoinPathDesc& o) const {
        return node == o.node && floor == o.floor && k == o.k &&
               phase == o.phase && money == o.money && shop == o.shop;
    }
    bool operator<(const CoinPathDesc& o) const {
        if (node != o.node) return node < o.node;
        if (floor != o.floor) return floor < o.floor;
        if (k != o.k) return k < o.k;
        int ra = phase_lex_rank(phase), rb = phase_lex_rank(o.phase);
        if (ra != rb) return ra < rb;
        if (money != o.money) return money < o.money;
        return shop < o.shop;
    }
};

struct CoinPathRow {
    Frac64 prob;
    double prob_d;
    CoinPathDesc desc;
    int32_t next_g;
    int32_t next_f;
};

struct CoinPathList {
    std::vector<CoinPathRow> rows;
    std::vector<int64_t> int_weights;  // precomputed _fraction_weights!
    int64_t total_weight = 0;
};

class CoinPathTable {
public:
    // Indexed by [node (1..46) - 1][k (0..4)][gf_idx (0..20)]
    static constexpr int SIZE = 46 * 5 * 21;

    const CoinPathList& get(int node, int k, int gf_idx) {
        ensure_init();
        int idx = ((node - 1) * 5 + k) * 21 + gf_idx;
        return entries_[idx];
    }

private:
    std::once_flag init_flag_;
    std::vector<CoinPathList> entries_;

    void ensure_init() {
        std::call_once(init_flag_, [this]() {
            entries_.resize(SIZE);
            for (int node = 1; node <= 46; ++node) {
                for (int k = 0; k <= 4; ++k) {
                    for (int gf = 0; gf < 21; ++gf) {
                        int g, f;
                        idx_to_gf(gf, g, f);
                        compute_entry(node, k, g, f, entries_[((node - 1) * 5 + k) * 21 + gf]);
                    }
                }
            }
        });
    }

    static void compute_entry(int node, int k, int g, int f, CoinPathList& out) {
        struct StackItem {
            Frac64 p;
            int pos, kk, gg, ff, money;
        };
        struct Key {
            CoinPathDesc desc;
            int gg, ff;
            bool operator<(const Key& o) const {
                if (!(desc == o.desc)) return desc < o.desc;
                if (gg != o.gg) return gg < o.gg;
                return ff < o.ff;
            }
            bool operator==(const Key& o) const {
                return desc == o.desc && gg == o.gg && ff == o.ff;
            }
        };
        std::vector<StackItem> stack;
        stack.push_back({Frac64(1, 1), node, k, g, f, 0});
        std::vector<std::pair<Key, Frac64>> raw;

        while (!stack.empty()) {
            StackItem cur = stack.back();
            stack.pop_back();
            if (cur.pos > ROUTE_LEN) {
                Key key{{cur.pos, 20, cur.kk, PHASE_END, cur.money, 0}, cur.gg, cur.ff};
                raw.push_back({key, cur.p});
                continue;
            }
            int rkind = ROUTE_KIND[cur.pos - 1];
            int rfloor = ROUTE_FLOOR[cur.pos - 1];
            int rarg = ROUTE_ARG[cur.pos - 1];
            int npos = cur.pos + 1;

            if (rkind == 0) {  // BATTLE
                int nkk = cur.kk < 4 ? cur.kk + 1 : 4;
                int pb_num = (cur.gg >= 5) ? 0 : (30 * (cur.ff + 1) < 100 ? 30 * (cur.ff + 1) : 100);
                Frac64 pb(pb_num, 101);
                Frac64 one_minus_pb(101 - pb_num, 101);
                if (pb_num > 0) {
                    stack.push_back({cur.p * pb, npos, nkk, cur.gg + 1, 0, cur.money + rarg + 50});
                }
                if (pb_num < 101) {
                    int nff = (cur.gg >= 5) ? 0 : (cur.ff + 1 < 3 ? cur.ff + 1 : 3);
                    stack.push_back({cur.p * one_minus_pb, npos, nkk, cur.gg, nff, cur.money + rarg});
                }
            } else if (rkind == 2) {  // EXTRA
                int pe_num = 30 * cur.kk < 100 ? 30 * cur.kk : 100;
                Frac64 pe(pe_num, 101);
                Frac64 one_minus_pe(101 - pe_num, 101);
                if (pe_num > 0) {
                    Key key{{npos, rfloor, 0, PHASE_EVENT_DRAW, cur.money, 0}, cur.gg, cur.ff};
                    raw.push_back({key, cur.p * pe});
                }
                if (pe_num < 101) {
                    stack.push_back({cur.p * one_minus_pe, npos, cur.kk, cur.gg, cur.ff, cur.money});
                }
            } else {
                int ph = PHASE_DRAW;
                if (rkind == 1) ph = PHASE_CORE;
                else if (rkind == 3) ph = PHASE_EVENT_DRAW;
                else if (rkind == 4) ph = PHASE_DRAW;
                else if (rkind == 5) ph = PHASE_SHOP_UNSEEN;
                int shop = (rkind == 5) ? rarg : 0;
                Key key{{npos, rfloor, cur.kk, ph, cur.money, shop}, cur.gg, cur.ff};
                raw.push_back({key, cur.p});
            }
        }

        std::sort(raw.begin(), raw.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });

        out.rows.clear();
        for (const auto& item : raw) {
            if (!out.rows.empty() &&
                out.rows.back().desc == item.first.desc &&
                out.rows.back().next_g == item.first.gg &&
                out.rows.back().next_f == item.first.ff) {
                out.rows.back().prob = out.rows.back().prob + item.second;
            } else {
                out.rows.push_back({item.second, 0.0, item.first.desc, item.first.gg, item.first.ff});
            }
        }

        int64_t lcm_den = 1;
        for (auto& r : out.rows) {
            r.prob_d = static_cast<double>(r.prob.num) / static_cast<double>(r.prob.den);
            lcm_den = lcm_den / gcd64(lcm_den, r.prob.den) * r.prob.den;
        }
        out.int_weights.resize(out.rows.size());
        out.total_weight = 0;
        for (size_t i = 0; i < out.rows.size(); ++i) {
            int64_t wi = out.rows[i].prob.num * (lcm_den / out.rows[i].prob.den);
            out.int_weights[i] = wi;
            out.total_weight += wi;
        }
    }
};

CoinPathTable& global_coin_paths() {
    static CoinPathTable tbl;
    return tbl;
}

// ============================================================================
// 4. Brew & Melody Optimizers (exact port of stella_fast.cpp / modifiers.py)
// ============================================================================

inline double step_marginal_value(
    int target, uint8_t must_max6, double priority_weight, int level_after_inc,
    double w_must6, double w_secondary, double w_extra
) {
    if (must_max6 && level_after_inc <= MAX_POT_LV) {
        return priority_weight > 0.0 ? priority_weight : w_must6;
    }
    if (target > 0 && level_after_inc <= target) {
        return priority_weight > 0.0 ? priority_weight : w_secondary;
    }
    return w_extra;
}

struct BrewResult {
    int32_t mod_levels[64];
    int points_moved;
    int must6_total;
    int must6_unlocked;
    int must6_maxed_before;
    int must6_maxed_after;
    bool all_must6_before;
    bool all_must6_after;
};

void brew_core(
    int n,
    const int32_t* target,
    const int32_t* actual,
    const uint8_t* must_max6,
    const double* priority_weight,
    int budget,
    double w_must6,
    double w_secondary,
    double w_extra,
    double all_must6_bonus,
    BrewResult& out
) {
    if (budget < 0) budget = 0;
    if (n > 64) n = 64;

    int must6_indices[64];
    int m6_total = 0;
    int m6_unlocked = 0;
    int m6_maxed_before = 0;
    for (int i = 0; i < n; ++i) {
        if (must_max6[i]) {
            must6_indices[m6_total++] = i;
            if (actual[i] >= 1) ++m6_unlocked;
            if (actual[i] >= MAX_POT_LV) ++m6_maxed_before;
        }
    }
    bool all_m6_before = (m6_maxed_before == m6_total);

    auto get_pw = [&](int idx) -> double {
        return priority_weight ? priority_weight[idx] : 0.0;
    };

    auto score_levels = [&](const int32_t* lvls) -> double {
        double total = 0.0;
        int maxed_m6 = 0;
        for (int i = 0; i < n; ++i) {
            int lv = lvls[i];
            double pw = get_pw(i);
            for (int k = 1; k <= lv; ++k) {
                total += step_marginal_value(target[i], must_max6[i], pw, k, w_must6, w_secondary, w_extra);
            }
            if (must_max6[i] && lv >= MAX_POT_LV) ++maxed_m6;
        }
        if (m6_total > 0 && maxed_m6 == m6_total) total += all_must6_bonus;
        return total;
    };

    auto greedy_transfer = [&](int32_t* lvls, int rem_budget, const uint8_t* locked) {
        int moved = 0;
        while (moved < rem_budget) {
            // O(N) exact equivalent of nested (r_idx, d_idx) loop with identical tie-breaking:
            // track top-2 receivers (highest gain_r, earliest r_idx) and top-2 donors (lowest loss_d, earliest d_idx)
            double r1_val = -1e300, r2_val = -1e300;
            int r1_idx = -1, r2_idx = -1;
            double d1_val = 1e300, d2_val = 1e300;
            int d1_idx = -1, d2_idx = -1;
            for (int i = 0; i < n; ++i) {
                int lv = lvls[i];
                if (lv >= MIN_ACQ_LV && lv < MAX_POT_LV) {
                    double gr = step_marginal_value(
                        target[i], must_max6[i], get_pw(i), lv + 1,
                        w_must6, w_secondary, w_extra
                    );
                    if (gr > r1_val) {
                        r2_val = r1_val; r2_idx = r1_idx;
                        r1_val = gr; r1_idx = i;
                    } else if (gr > r2_val) {
                        r2_val = gr; r2_idx = i;
                    }
                }
                if (lv > MIN_ACQ_LV && !(locked && locked[i])) {
                    double ld = step_marginal_value(
                        target[i], must_max6[i], get_pw(i), lv,
                        w_must6, w_secondary, w_extra
                    );
                    if (ld < d1_val) {
                        d2_val = d1_val; d2_idx = d1_idx;
                        d1_val = ld; d1_idx = i;
                    } else if (ld < d2_val) {
                        d2_val = ld; d2_idx = i;
                    }
                }
            }
            if (r1_idx < 0 || d1_idx < 0) break;
            int best_r = -1, best_d = -1;
            double best_gain = 1e-12;
            if (r1_idx != d1_idx) {
                double net = r1_val - d1_val;
                if (net > best_gain) { best_gain = net; best_r = r1_idx; best_d = d1_idx; }
            } else {
                // Compare (r1, d2) vs (r2, d1) with exact tie-breaking (earlier r_idx wins)
                if (d2_idx >= 0) {
                    double net1 = r1_val - d2_val;
                    if (net1 > best_gain) { best_gain = net1; best_r = r1_idx; best_d = d2_idx; }
                }
                if (r2_idx >= 0) {
                    double net2 = r2_val - d1_val;
                    if (net2 > best_gain || (net2 == best_gain && best_r >= 0 && r2_idx < best_r)) {
                        best_gain = net2; best_r = r2_idx; best_d = d1_idx;
                    }
                }
            }
            if (best_d < 0) break;
            lvls[best_d] -= 1;
            lvls[best_r] += 1;
            ++moved;
        }
    };

    int32_t best_lvls[64];
    for (int i = 0; i < n; ++i) best_lvls[i] = actual[i];

    if (budget > 0 && n > 0) {
        double best_score = score_levels(best_lvls);
        int32_t cand1[64];
        for (int i = 0; i < n; ++i) cand1[i] = actual[i];
        greedy_transfer(cand1, budget, nullptr);
        double s1 = score_levels(cand1);
        if (s1 > best_score) {
            for (int i = 0; i < n; ++i) best_lvls[i] = cand1[i];
            best_score = s1;
        }

        if (m6_total > 0 && m6_unlocked == m6_total) {
            int total_deficit = 0;
            uint8_t is_m6_locked[64];
            std::memset(is_m6_locked, 0, sizeof(is_m6_locked));
            for (int k = 0; k < m6_total; ++k) {
                int idx = must6_indices[k];
                is_m6_locked[idx] = 1;
                if (actual[idx] < MAX_POT_LV) total_deficit += (MAX_POT_LV - actual[idx]);
            }
            if (total_deficit >= 0 && total_deficit <= budget) {
                struct DonorStep { double loss; int idx; };
                DonorStep donors[384];
                int donor_cnt = 0;
                for (int d_idx = 0; d_idx < n; ++d_idx) {
                    if (is_m6_locked[d_idx] || actual[d_idx] <= MIN_ACQ_LV) continue;
                    double pw = get_pw(d_idx);
                    for (int lv = actual[d_idx]; lv > MIN_ACQ_LV; --lv) {
                        double loss = step_marginal_value(
                            target[d_idx], must_max6[d_idx], pw, lv, w_must6, w_secondary, w_extra
                        );
                        donors[donor_cnt++] = {loss, d_idx};
                    }
                }
                if (donor_cnt >= total_deficit) {
                    std::stable_sort(donors, donors + donor_cnt, [](const DonorStep& a, const DonorStep& b) {
                        return a.loss < b.loss;
                    });
                    int32_t cand2[64];
                    for (int i = 0; i < n; ++i) cand2[i] = actual[i];
                    for (int k = 0; k < total_deficit; ++k) cand2[donors[k].idx] -= 1;
                    for (int k = 0; k < m6_total; ++k) {
                        int idx = must6_indices[k];
                        if (actual[idx] < MAX_POT_LV) cand2[idx] += (MAX_POT_LV - actual[idx]);
                    }
                    greedy_transfer(cand2, budget - total_deficit, is_m6_locked);
                    double s2 = score_levels(cand2);
                    if (s2 > best_score) {
                        for (int i = 0; i < n; ++i) best_lvls[i] = cand2[i];
                        best_score = s2;
                    }
                }
            }
        }
    }

    int pos_moved = 0;
    int m6_maxed_after = 0;
    for (int i = 0; i < n; ++i) {
        out.mod_levels[i] = best_lvls[i];
        int d = best_lvls[i] - actual[i];
        if (d > 0) pos_moved += d;
        if (must_max6[i] && best_lvls[i] >= MAX_POT_LV) ++m6_maxed_after;
    }
    out.points_moved = pos_moved;
    out.must6_total = m6_total;
    out.must6_unlocked = m6_unlocked;
    out.must6_maxed_before = m6_maxed_before;
    out.must6_maxed_after = m6_maxed_after;
    out.all_must6_before = all_m6_before;
    out.all_must6_after = (m6_maxed_after == m6_total);
}

struct ConcertoTables {
    int g_count;
    const int32_t* group_tier_offsets;
    const int32_t* tier_req_offsets;
    const int32_t* req_note_idx;
    const int32_t* req_cnt;
    const int32_t* tier_scores;
};

inline void eval_concerto_levels(const int32_t* notes, const ConcertoTables& tbl, int32_t* out_lvs) {
    for (int g = 0; g < tbl.g_count; ++g) {
        int lv = 0;
        int t_begin = tbl.group_tier_offsets[g];
        int t_end = tbl.group_tier_offsets[g + 1];
        for (int t = t_begin; t < t_end; ++t) {
            int r_begin = tbl.tier_req_offsets[t];
            int r_end = tbl.tier_req_offsets[t + 1];
            bool ok = true;
            for (int r = r_begin; r < r_end; ++r) {
                if (notes[tbl.req_note_idx[r]] < tbl.req_cnt[r]) {
                    ok = false;
                    break;
                }
            }
            if (ok) lv = (t - t_begin) + 1;
            else break;
        }
        out_lvs[g] = lv;
    }
}

struct OvDim { int min_take; int max_take; int dim; };
struct PairInt { int val; int dim; };

bool min_transfer_for_floors(
    const int32_t* orig, const int32_t* floors, int budget, int& out_moved, int32_t* out_mod
) {
    int need_per_dim[NUM_NOTES];
    int total_need = 0;
    for (int j = 0; j < NUM_NOTES; ++j) {
        if (floors[j] > orig[j]) {
            if (floors[j] > MAX_MOD_NOTE) return false;
            int diff = floors[j] - orig[j];
            need_per_dim[j] = diff;
            total_need += diff;
        } else {
            need_per_dim[j] = 0;
        }
    }
    if (total_need > budget) return false;
    if (total_need == 0) {
        out_moved = 0;
        for (int j = 0; j < NUM_NOTES; ++j) out_mod[j] = orig[j];
        return true;
    }

    PairInt surplus_normal[NUM_NOTES];
    int n_normal = 0;
    int total_normal_avail = 0;
    for (int j = 0; j < NUM_NOTES; ++j) {
        if (need_per_dim[j] == 0 && orig[j] <= MAX_MOD_NOTE) {
            int avail = orig[j] - floors[j];
            if (avail > 0) {
                surplus_normal[n_normal++] = {avail, j};
                total_normal_avail += avail;
            }
        }
    }

    if (total_normal_avail >= total_need) {
        for (int j = 0; j < NUM_NOTES; ++j) out_mod[j] = orig[j] + need_per_dim[j];
        int rem = total_need;
        std::stable_sort(surplus_normal, surplus_normal + n_normal, [&](const PairInt& a, const PairInt& b) {
            int fa = floors[a.dim] > 0 ? 1 : 0;
            int fb = floors[b.dim] > 0 ? 1 : 0;
            if (fa != fb) return fa < fb;
            return a.val > b.val;
        });
        for (int i = 0; i < n_normal && rem > 0; ++i) {
            int take = surplus_normal[i].val < rem ? surplus_normal[i].val : rem;
            out_mod[surplus_normal[i].dim] -= take;
            rem -= take;
        }
        out_moved = total_need;
        return true;
    }

    OvDim overflow_dims[NUM_NOTES];
    int n_ov = 0;
    for (int j = 0; j < NUM_NOTES; ++j) {
        if (need_per_dim[j] == 0 && orig[j] > MAX_MOD_NOTE && floors[j] <= MAX_MOD_NOTE) {
            int min_take = orig[j] - MAX_MOD_NOTE;
            int max_take = orig[j] - floors[j];
            if (max_take >= min_take && min_take <= budget) {
                overflow_dims[n_ov++] = {min_take, max_take, j};
            }
        }
    }
    if (n_ov == 0) return false;

    PairInt excess_receivers[NUM_NOTES];
    int n_exc = 0;
    int total_excess_cap = 0;
    for (int k = 0; k < NUM_NOTES; ++k) {
        if (orig[k] <= MAX_MOD_NOTE) {
            int base_k = orig[k] > floors[k] ? orig[k] : floors[k];
            int headroom = MAX_MOD_NOTE - base_k;
            if (headroom > 0) {
                excess_receivers[n_exc++] = {headroom, k};
                total_excess_cap += headroom;
            }
        }
    }

    std::stable_sort(overflow_dims, overflow_dims + n_ov, [](const OvDim& a, const OvDim& b) {
        if (a.min_take != b.min_take) return a.min_take < b.min_take;
        return a.max_take > b.max_take;
    });

    int best_t = budget + 1;
    OvDim best_subset[NUM_NOTES];
    int best_len = 0;
    bool has_best = false;
    OvDim cur_subset[NUM_NOTES];
    int cur_len = 0;

    auto search_subset = [&](auto&& self, int idx, int min_sum, int max_sum) -> void {
        if (min_sum > budget || min_sum >= best_t) return;
        if (cur_len > 0) {
            int t_cand = total_need > min_sum ? total_need : min_sum;
            if (t_cand <= budget && t_cand <= max_sum + total_normal_avail) {
                int excess = t_cand - total_need;
                if (excess <= total_excess_cap) {
                    if (t_cand < best_t || (t_cand == best_t && (!has_best || cur_len < best_len))) {
                        best_t = t_cand;
                        best_len = cur_len;
                        has_best = true;
                        for (int i = 0; i < cur_len; ++i) best_subset[i] = cur_subset[i];
                    }
                }
            }
        }
        if (idx == n_ov) return;
        for (int nxt = idx; nxt < n_ov; ++nxt) {
            int mt = overflow_dims[nxt].min_take;
            int xt = overflow_dims[nxt].max_take;
            if (min_sum + mt > budget || min_sum + mt >= best_t) break;
            cur_subset[cur_len++] = overflow_dims[nxt];
            self(self, nxt + 1, min_sum + mt, max_sum + xt);
            --cur_len;
        }
    };

    search_subset(search_subset, 0, 0, 0);
    if (!has_best) return false;

    for (int j = 0; j < NUM_NOTES; ++j) out_mod[j] = orig[j] + need_per_dim[j];
    int min_sum = 0;
    for (int i = 0; i < best_len; ++i) {
        out_mod[best_subset[i].dim] -= best_subset[i].min_take;
        min_sum += best_subset[i].min_take;
    }

    if (min_sum <= total_need) {
        int rem = total_need - min_sum;
        OvDim sorted_sub[NUM_NOTES];
        for (int i = 0; i < best_len; ++i) sorted_sub[i] = best_subset[i];
        std::stable_sort(sorted_sub, sorted_sub + best_len, [](const OvDim& a, const OvDim& b) {
            return (a.max_take - a.min_take) > (b.max_take - b.min_take);
        });
        for (int i = 0; i < best_len && rem > 0; ++i) {
            int extra = sorted_sub[i].max_take - sorted_sub[i].min_take;
            if (extra > 0) {
                int take = extra < rem ? extra : rem;
                out_mod[sorted_sub[i].dim] -= take;
                rem -= take;
            }
        }
        if (rem > 0) {
            std::stable_sort(surplus_normal, surplus_normal + n_normal, [&](const PairInt& a, const PairInt& b) {
                int fa = floors[a.dim] > 0 ? 1 : 0;
                int fb = floors[b.dim] > 0 ? 1 : 0;
                if (fa != fb) return fa < fb;
                return a.val > b.val;
            });
            for (int i = 0; i < n_normal && rem > 0; ++i) {
                int take = surplus_normal[i].val < rem ? surplus_normal[i].val : rem;
                out_mod[surplus_normal[i].dim] -= take;
                rem -= take;
            }
        }
    } else {
        int excess = min_sum - total_need;
        std::stable_sort(excess_receivers, excess_receivers + n_exc, [&](const PairInt& a, const PairInt& b) {
            int fa = floors[a.dim] == 0 ? 1 : 0;
            int fb = floors[b.dim] == 0 ? 1 : 0;
            if (fa != fb) return fa < fb;
            return a.val > b.val;
        });
        for (int i = 0; i < n_exc && excess > 0; ++i) {
            int give = excess_receivers[i].val < excess ? excess_receivers[i].val : excess;
            out_mod[excess_receivers[i].dim] += give;
            excess -= give;
        }
    }

    out_moved = best_t;
    return true;
}

struct MelodyResult {
    int32_t mod_notes[NUM_NOTES];
    int32_t lv_before[16];
    int32_t lv_after[16];
    int notes_moved;
    int lv1_before;
    int lv1_after;
    int extra_levels_after;
    int sum_lv_before;
    int sum_lv_after;
    bool all_lv1_before;
    bool all_lv1_after;
};

void melody_core(
    const int32_t* orig,
    const ConcertoTables& tbl,
    int budget,
    const double* group_extra_weights,
    double w_lv1,
    double w_extra_lv,
    MelodyResult& out
) {
    if (budget < 0) budget = 0;
    int g_count = tbl.g_count;
    if (g_count > 16) g_count = 16;

    double g_weights[16];
    for (int i = 0; i < g_count; ++i) {
        g_weights[i] = group_extra_weights ? group_extra_weights[i] : 1.0;
    }

    eval_concerto_levels(orig, tbl, out.lv_before);
    int lv1_before = 0;
    int sum_lv_before = 0;
    for (int i = 0; i < g_count; ++i) {
        if (out.lv_before[i] >= 1) ++lv1_before;
        sum_lv_before += out.lv_before[i];
    }

    if (budget == 0 || g_count == 0) {
        for (int j = 0; j < NUM_NOTES; ++j) out.mod_notes[j] = orig[j];
        int extra_after = 0;
        for (int i = 0; i < g_count; ++i) {
            out.lv_after[i] = out.lv_before[i];
            if (out.lv_before[i] > 1) extra_after += (out.lv_before[i] - 1);
        }
        out.notes_moved = 0;
        out.lv1_before = lv1_before;
        out.lv1_after = lv1_before;
        out.extra_levels_after = extra_after;
        out.sum_lv_before = sum_lv_before;
        out.sum_lv_after = sum_lv_before;
        out.all_lv1_before = (g_count > 0 && lv1_before == g_count);
        out.all_lv1_after = (g_count > 0 && lv1_before == g_count);
        return;
    }

    int max_reachable[16];
    for (int g = 0; g < g_count; ++g) {
        int reach = 0;
        int t_begin = tbl.group_tier_offsets[g];
        int t_end = tbl.group_tier_offsets[g + 1];
        for (int t = t_begin; t < t_end; ++t) {
            int need = 0;
            bool ok_cap = true;
            for (int r = tbl.tier_req_offsets[t]; r < tbl.tier_req_offsets[t + 1]; ++r) {
                int ni = tbl.req_note_idx[r];
                int cnt = tbl.req_cnt[r];
                if (cnt > orig[ni]) need += (cnt - orig[ni]);
                if (cnt > MAX_MOD_NOTE && orig[ni] < cnt) {
                    ok_cap = false;
                    break;
                }
            }
            if (ok_cap && need <= budget) reach = (t - t_begin) + 1;
            else break;
        }
        max_reachable[g] = reach;
    }

    auto key_of = [&](const int32_t* lvs, int& out_lv1, double& out_extra) -> void {
        int lv1_cnt = 0;
        double extra_val = 0.0;
        for (int i = 0; i < g_count; ++i) {
            if (lvs[i] >= 1) ++lv1_cnt;
            if (lvs[i] > 1) extra_val += static_cast<double>(lvs[i] - 1) * g_weights[i];
        }
        out_lv1 = lv1_cnt;
        out_extra = extra_val;
    };

    (void)w_lv1;
    (void)w_extra_lv;

    int best_lv1 = 0;
    double best_extra = 0.0;
    key_of(out.lv_before, best_lv1, best_extra);
    int best_moved = 0;
    int32_t best_notes[NUM_NOTES];
    for (int j = 0; j < NUM_NOTES; ++j) best_notes[j] = orig[j];

    int suffix_max_lv1[17];
    double suffix_max_extra[17];
    suffix_max_lv1[g_count] = 0;
    suffix_max_extra[g_count] = 0.0;
    for (int i = g_count - 1; i >= 0; --i) {
        int r = max_reachable[i];
        suffix_max_lv1[i] = suffix_max_lv1[i + 1] + (r >= 1 ? 1 : 0);
        suffix_max_extra[i] = suffix_max_extra[i + 1] + (r > 1 ? static_cast<double>(r - 1) * g_weights[i] : 0.0);
    }

    int32_t cur_floors[NUM_NOTES];
    std::memset(cur_floors, 0, sizeof(cur_floors));
    int32_t tmp_mod[NUM_NOTES];
    int32_t tmp_lvs[16];

    auto is_strict_better = [&](int cand_lv1, double cand_extra, int cand_moved) -> bool {
        if (cand_lv1 != best_lv1) return cand_lv1 > best_lv1;
        if (std::fabs(cand_extra - best_extra) > 1e-9) return cand_extra > best_extra;
        return cand_moved < best_moved;
    };

    auto dfs = [&](auto&& self, int g_idx, int cur_need, int acc_lv1, double acc_extra) -> void {
        int ub_lv1 = acc_lv1 + suffix_max_lv1[g_idx];
        double ub_extra = acc_extra + suffix_max_extra[g_idx];
        if (ub_lv1 < best_lv1) return;
        if (ub_lv1 == best_lv1 && ub_extra < best_extra - 1e-9) return;
        if (g_idx == g_count) {
            int moved = 0;
            if (!min_transfer_for_floors(orig, cur_floors, budget, moved, tmp_mod)) return;
            eval_concerto_levels(tmp_mod, tbl, tmp_lvs);
            int cand_lv1 = 0;
            double cand_extra = 0.0;
            key_of(tmp_lvs, cand_lv1, cand_extra);
            if (is_strict_better(cand_lv1, cand_extra, moved)) {
                best_lv1 = cand_lv1;
                best_extra = cand_extra;
                best_moved = moved;
                for (int j = 0; j < NUM_NOTES; ++j) best_notes[j] = tmp_mod[j];
            }
            return;
        }

        int t_begin = tbl.group_tier_offsets[g_idx];
        for (int cand_lv = max_reachable[g_idx]; cand_lv >= 0; --cand_lv) {
            if (cand_lv == 0) {
                self(self, g_idx + 1, cur_need, acc_lv1, acc_extra);
                continue;
            }
            int t = t_begin + (cand_lv - 1);
            int r_begin = tbl.tier_req_offsets[t];
            int r_end = tbl.tier_req_offsets[t + 1];
            int changed_ni[NUM_NOTES];
            int changed_old[NUM_NOTES];
            int n_changed = 0;
            int delta_need = 0;
            bool feasible = true;
            for (int r = r_begin; r < r_end; ++r) {
                int ni = tbl.req_note_idx[r];
                int cnt = tbl.req_cnt[r];
                int old_f = cur_floors[ni];
                if (cnt > old_f) {
                    if (cnt > orig[ni] && cnt > MAX_MOD_NOTE) {
                        feasible = false;
                        break;
                    }
                    int old_d = old_f > orig[ni] ? (old_f - orig[ni]) : 0;
                    int new_d = cnt > orig[ni] ? (cnt - orig[ni]) : 0;
                    delta_need += (new_d - old_d);
                    changed_ni[n_changed] = ni;
                    changed_old[n_changed] = old_f;
                    ++n_changed;
                    cur_floors[ni] = cnt;
                }
            }
            if (feasible && cur_need + delta_need <= budget) {
                double add_extra = (cand_lv > 1 ? static_cast<double>(cand_lv - 1) * g_weights[g_idx] : 0.0);
                self(self, g_idx + 1, cur_need + delta_need, acc_lv1 + 1, acc_extra + add_extra);
            }
            for (int c = 0; c < n_changed; ++c) {
                cur_floors[changed_ni[c]] = changed_old[c];
            }
        }
    };

    dfs(dfs, 0, 0, 0, 0.0);

    int pos_moved = 0;
    for (int j = 0; j < NUM_NOTES; ++j) {
        out.mod_notes[j] = best_notes[j];
        int d = best_notes[j] - orig[j];
        if (d > 0) pos_moved += d;
    }
    eval_concerto_levels(best_notes, tbl, out.lv_after);
    int lv1_after = 0;
    int sum_lv_after = 0;
    int extra_after = 0;
    for (int i = 0; i < g_count; ++i) {
        if (out.lv_after[i] >= 1) ++lv1_after;
        sum_lv_after += out.lv_after[i];
        if (out.lv_after[i] > 1) extra_after += (out.lv_after[i] - 1);
    }
    out.notes_moved = pos_moved;
    out.lv1_before = lv1_before;
    out.lv1_after = lv1_after;
    out.extra_levels_after = extra_after;
    out.sum_lv_before = sum_lv_before;
    out.sum_lv_after = sum_lv_after;
    out.all_lv1_before = (g_count > 0 && lv1_before == g_count);
    out.all_lv1_after = (g_count > 0 && lv1_after == g_count);
}

// ============================================================================
// 5. Batch Config & Flat POD Environment State
// ============================================================================

struct BatchConfig {
    int32_t n_D;
    int32_t pool_D[NUM_NOTES];
    int32_t drop_nids[NUM_NOTES];
    int32_t n_C;
    int32_t pool_C[NUM_NOTES];
    int32_t n_N;
    int32_t pool_N[NUM_NOTES];
    uint8_t drop_mask[NUM_NOTES];

    int32_t g_count;
    std::vector<int32_t> group_tier_offsets;
    std::vector<int32_t> tier_req_offsets;
    std::vector<int32_t> req_note_idx;
    std::vector<int32_t> req_cnt;
    std::vector<int32_t> tier_scores;

    ObjectiveConfigC obj_cfg;
    int32_t pot_budget;
    int32_t note_budget;
    uint8_t strict_live_events;  // 1=strict CN 2.0.0 live event_policy parity (default), 0=legacy SKIP_EVENT
    uint8_t allow_buy_note;      // 1=allow BUY_NOTE actions (default), 0=disable note buying in shop

    // Precomputed static lv1 concerto demand per note coordinate
    float lv1_req[NUM_NOTES];
    float demand_freq[NUM_NOTES];

    ConcertoTables concerto_view() const {
        return ConcertoTables{
            g_count,
            group_tier_offsets.data(),
            tier_req_offsets.data(),
            req_note_idx.data(),
            req_cnt.data(),
            tier_scores.empty() ? nullptr : tier_scores.data()
        };
    }
};

struct ShopGoodC {
    int32_t sid;
    int32_t is_note;
    int32_t note_id;
    int32_t quantity;
    int32_t base_price;
    int32_t price;
    int32_t role;
    int32_t generation;
    int32_t cause;
    int32_t purchased;
};

struct ActionC {
    int32_t kind;   // JK_* for joint actions, PK_* for pure actions
    int32_t index;
    int32_t price;
    int32_t type;
    int32_t sid;    // for SHOP drink/note actions (-1 otherwise)
};

// Flat POD struct -> cloning an entire batch is a single memcpy!
struct SimEnv {
    PyMT19937 core_rng;
    PyMT19937 note_rng;

    // Core PublicState
    int32_t phase;
    int32_t node;
    int32_t floor;
    int32_t h_count;
    int32_t h_rows[MAX_H_ROWS][5];  // sorted by (role, quality, target, level)
    int32_t pool_len[6];
    int32_t pools[6][9];
    int32_t cap;
    uint8_t P;
    uint8_t Q;
    int32_t h;
    double eBel[BELIEF_DIM];
    double cBel[BELIEF_DIM];
    int32_t coins;
    uint8_t freeEnhance;
    int32_t paidIndex;
    int32_t stock[2][3];
    int32_t restocks;
    uint8_t firstInitial;
    int32_t shopReturnPhase;
    int32_t shopOrdinal;
    int32_t offer_count;
    int32_t offer[MAX_OFFERS][7];
    uint8_t has_source;
    int32_t src_rarity;
    int32_t src_roleMode;
    int32_t src_boundRole;
    int32_t src_returnPhase;
    uint8_t src_rerollAllowed;
    int32_t k;
    uint32_t seen_mask;
    int32_t eventId;
    int32_t ev_opt_count;
    int32_t ev_options[MAX_EV_OPTS];

    // Joint PublicState
    int32_t notes[NUM_NOTES];
    int32_t goods_count;
    ShopGoodC goods[MAX_GOODS];
    int32_t shelf_generation;
    int32_t shelf_cause;
    int32_t ev_disabled_count;
    int32_t ev_disabled[MAX_EV_OPTS];
    int32_t event_option_cnt;  // -1 if None
    int32_t steps;

    // Core Latent
    int32_t gE;
    int32_t fE;
    int32_t gC;
    int32_t fC;

    // Note Latent
    int32_t bonus_budget;
    int32_t early_extra_floor;   // 0 = None
    int32_t middle_extra_floor;  // 0 = None
    int32_t late_extra_0;
    int32_t late_extra_1;
    int32_t processed_len;
    int32_t processed_floors[16];
    uint8_t boss_need_recovery;
    int32_t surprise_used;
    int32_t surprise_failures;
    int32_t type_counts_B[NUM_NOTES];
    int32_t type_counts_E[NUM_NOTES];
    uint8_t supply_issued;
    uint8_t opening_issued;

    // Cached legal actions (always valid at decision states)
    int32_t act_count;
    ActionC actions[MAX_ACTIONS];
    int32_t pure_act_count;
    ActionC pure_actions[MAX_ACTIONS];
    int32_t joint_to_pure[MAX_ACTIONS];

    // Exact memoized melody & brew results for encode_joint_env (invalidated automatically via memcmp / version)
    mutable uint8_t mel_cache_valid;
    mutable int32_t cached_mel_notes[NUM_NOTES];
    mutable MelodyResult cached_mel;
    mutable uint8_t brew_cache_valid;
    mutable BrewResult cached_brew;
    uint8_t runtime_error;
};

struct BatchHandle {
    std::shared_ptr<const BatchConfig> cfg;
    std::vector<SimEnv> envs;
};

// ============================================================================
// 6. Core & Note Kernel Operations (exact stella_sim.py / note_kernel.py parity)
// ============================================================================

void hist_change(SimEnv& env, int role, int qual, int target, int level, int delta) {
    // Keep h_rows sorted lexicographically by (role, qual, target, level)
    int pos = 0;
    while (pos < env.h_count) {
        const int32_t* r = env.h_rows[pos];
        if (r[0] == role && r[1] == qual && r[2] == target && r[3] == level) {
            int nv = r[4] + delta;
            if (nv <= 0) {
                for (int j = pos; j < env.h_count - 1; ++j) {
                    std::memcpy(env.h_rows[j], env.h_rows[j + 1], 5 * sizeof(int32_t));
                }
                --env.h_count;
            } else {
                env.h_rows[pos][4] = nv;
            }
            return;
        }
        bool greater = (r[0] > role) ||
                       (r[0] == role && (r[1] > qual ||
                       (r[1] == qual && (r[2] > target ||
                       (r[2] == target && r[3] > level)))));
        if (greater) break;
        ++pos;
    }
    if (delta > 0 && env.h_count < MAX_H_ROWS) {
        for (int j = env.h_count; j > pos; --j) {
            std::memcpy(env.h_rows[j], env.h_rows[j - 1], 5 * sizeof(int32_t));
        }
        env.h_rows[pos][0] = role;
        env.h_rows[pos][1] = qual;
        env.h_rows[pos][2] = target;
        env.h_rows[pos][3] = level;
        env.h_rows[pos][4] = delta;
        ++env.h_count;
    }
}

void new_note_latent(SimEnv& env, PyMT19937& rng) {
    int total = 2 + rng.randrange(3);  // choice((2, 3, 4))
    env.bonus_budget = total;
    env.early_extra_floor = (total == 4) ? EARLY_FLOORS[weighted_int32(rng, EARLY_WEIGHTS, 3)] : 0;
    env.middle_extra_floor = (total >= 3) ? MIDDLE_FLOORS[weighted_int32(rng, MIDDLE_WEIGHTS, 4)] : 0;

    int avail[4] = {14, 15, 17, 18};
    int32_t w[4] = {4, 4, 3, 3};
    int len = 4;
    int late[2];
    for (int step = 0; step < 2; ++step) {
        int idx = weighted_int32(rng, w, len);
        late[step] = avail[idx];
        for (int j = idx; j < len - 1; ++j) {
            avail[j] = avail[j + 1];
            w[j] = w[j + 1];
        }
        --len;
    }
    if (late[0] > late[1]) std::swap(late[0], late[1]);
    env.late_extra_0 = late[0];
    env.late_extra_1 = late[1];
    env.processed_len = 0;
    env.boss_need_recovery = 0;
    env.surprise_used = 0;
    env.surprise_failures = 0;
    std::memset(env.type_counts_B, 0, sizeof(env.type_counts_B));
    std::memset(env.type_counts_E, 0, sizeof(env.type_counts_E));
    env.supply_issued = 0;
    env.opening_issued = 0;
}

int draw_note_type(SimEnv& env, const BatchConfig& cfg, bool is_B, PyMT19937& rng) {
    int32_t* counts = is_B ? env.type_counts_B : env.type_counts_E;
    const int32_t* pool;
    int plen;
    if (cfg.n_C > 0 && cfg.n_N > 0) {
        if (rng.randrange(5) < 4) {
            pool = cfg.pool_C;
            plen = cfg.n_C;
        } else {
            pool = cfg.pool_N;
            plen = cfg.n_N;
        }
    } else {
        pool = cfg.pool_D;
        plen = cfg.n_D;
    }
    int32_t total_w = 0;
    for (int i = 0; i < plen; ++i) total_w += 7 + counts[pool[i]];
    int32_t u = rng.randrange(total_w);
    int chosen = pool[plen - 1];
    for (int i = 0; i < plen; ++i) {
        int32_t w = 7 + counts[pool[i]];
        if (u < w) {
            chosen = pool[i];
            break;
        }
        u -= w;
    }
    counts[chosen] += 1;
    return chosen;
}

bool draw_surprise(SimEnv& env, PyMT19937& rng) {
    if (env.surprise_used == 4) {
        env.surprise_failures = 0;
        return false;
    }
    int num = 1 + env.surprise_failures;
    bool ok = (num >= 5) ? true : (rng.randrange(5) < num);
    if (ok) {
        env.surprise_used += 1;
        env.surprise_failures = 0;
    } else {
        env.surprise_failures += 1;
    }
    return ok;
}

void run_opening_note_reward(SimEnv& env, const BatchConfig& cfg) {
    int chosen = draw_note_type(env, cfg, true, env.note_rng);
    bool s_ok = draw_surprise(env, env.note_rng);
    env.notes[chosen] += s_ok ? 9 : 3;
    env.opening_issued = 1;
}

void run_battle_notes(SimEnv& env, const BatchConfig& cfg, int floor) {
    int packages = 1;
    if (floor == 6 || floor == 13 || floor == 20) {
        bool success = env.boss_need_recovery ? true : (env.note_rng.randrange(5) < 3);
        env.boss_need_recovery = success ? 0 : 1;
        packages = success ? 5 : 2;
    } else if (floor == 1 || floor == 3 || floor == 4) {
        packages = (floor == env.early_extra_floor) ? 2 : 1;
    } else if (floor == 7 || floor == 8 || floor == 10 || floor == 11) {
        packages = (floor == env.middle_extra_floor) ? 2 : 1;
    } else {
        packages = (floor == env.late_extra_0 || floor == env.late_extra_1) ? 2 : 1;
    }

    for (int p = 0; p < packages; ++p) {
        int chosen = draw_note_type(env, cfg, true, env.note_rng);
        bool s_ok = draw_surprise(env, env.note_rng);
        env.notes[chosen] += s_ok ? 9 : 3;
    }

    if (env.processed_len < 16) {
        env.processed_floors[env.processed_len++] = floor;
    }
    if (floor == 18 && env.opening_issued && env.processed_len == 13) {
        bool match = true;
        for (int i = 0; i < 13; ++i) {
            if (env.processed_floors[i] != BATTLE_FLOORS[i]) {
                match = false;
                break;
            }
        }
        if (match) {
            env.surprise_used = 4;
            env.surprise_failures = 0;
        }
    }
}

void spend_notes(SimEnv& env, int count) {
    for (int s = 0; s < count; ++s) {
        int chosen = weighted_int32(env.note_rng, env.notes, NUM_NOTES);
        env.notes[chosen] -= 1;
    }
}

// ============================================================================
// 7. Legal Action Generation (exact joint world.py & pure stella_sim.py)
// ============================================================================

struct CardKey {
    int is_new;
    int role;
    int qual;
    int a;  // target (old) or index (new)
    int b;  // old_lv (old) or target (new)
    int c;  // new_lv
    bool operator<(const CardKey& o) const {
        if (is_new != o.is_new) return is_new < o.is_new;
        if (role != o.role) return role < o.role;
        if (qual != o.qual) return qual < o.qual;
        if (a != o.a) return a < o.a;
        if (b != o.b) return b < o.b;
        return c < o.c;
    }
};

void compute_page_actions(const SimEnv& env, ActionC* out_acts, int32_t& out_count, bool as_pure) {
    // Exact semantic deduplication & action_key sort matching stella_sim.legal_actions
    struct Entry {
        CardKey key;
        int32_t offer_idx_1;
        // semantic signature
        int is_new;
        int role, qual, target, old_lv, new_lv;
        int rem_pool_len;
        int rem_pool[9];
    };
    Entry entries[MAX_OFFERS];
    int n_ent = 0;

    for (int i = 0; i < env.offer_count; ++i) {
        const int32_t* c = env.offer[i];
        Entry e;
        e.offer_idx_1 = i + 1;
        e.is_new = c[0];
        e.role = c[1];
        e.qual = c[2];
        e.target = c[3];
        e.old_lv = c[4];
        e.new_lv = c[5];
        e.rem_pool_len = 0;
        if (c[0] == 0) {
            e.key = {0, c[1], c[2], c[3], c[4], c[5]};
        } else {
            int pi = 2 * (c[1] - 1) + (c[2] - 1);
            int plen = env.pool_len[pi];
            int j = c[6] - 1;
            for (int m = 0; m < plen; ++m) e.rem_pool[m] = env.pools[pi][m];
            e.rem_pool[j] = e.rem_pool[plen - 1];
            e.rem_pool_len = plen - 1;
            e.key = {1, c[1], c[2], c[6], c[3], c[5]};
        }
        bool dup = false;
        for (int prev = 0; prev < n_ent; ++prev) {
            const Entry& p = entries[prev];
            if (p.is_new != e.is_new) continue;
            if (e.is_new == 0) {
                if (p.role == e.role && p.qual == e.qual && p.target == e.target &&
                    p.old_lv == e.old_lv && p.new_lv == e.new_lv) {
                    dup = true;
                    break;
                }
            } else {
                if (p.role == e.role && p.qual == e.qual && p.target == e.target &&
                    p.new_lv == e.new_lv && p.rem_pool_len == e.rem_pool_len) {
                    bool same_pool = true;
                    for (int m = 0; m < e.rem_pool_len; ++m) {
                        if (p.rem_pool[m] != e.rem_pool[m]) {
                            same_pool = false;
                            break;
                        }
                    }
                    if (same_pool) {
                        dup = true;
                        break;
                    }
                }
            }
        }
        if (!dup) entries[n_ent++] = e;
    }

    std::sort(entries, entries + n_ent, [](const Entry& a, const Entry& b) {
        return a.key < b.key;
    });

    out_count = 0;
    for (int i = 0; i < n_ent; ++i) {
        out_acts[out_count++] = {as_pure ? PK_SELECT : JK_SELECT, entries[i].offer_idx_1, 0, 0, -1};
    }
    if (env.phase == PHASE_PAGE && env.coins >= 40 && (!env.has_source || env.src_rerollAllowed)) {
        out_acts[out_count++] = {as_pure ? PK_REROLL : JK_REROLL, 0, 40, 0, -1};
    }
}

void recompute_legal_actions(SimEnv& env, const BatchConfig& cfg) {
    env.act_count = 0;
    env.pure_act_count = 0;

    if (env.phase == PHASE_END || env.runtime_error != 0) return;

    if (env.phase == PHASE_PAGE || env.phase == PHASE_ENHANCE_PAGE) {
        compute_page_actions(env, env.actions, env.act_count, false);
        env.pure_act_count = env.act_count;
        for (int i = 0; i < env.act_count; ++i) {
            env.pure_actions[i] = env.actions[i];
            env.pure_actions[i].kind = (env.actions[i].kind == JK_SELECT) ? PK_SELECT : PK_REROLL;
            env.joint_to_pure[i] = i;
        }
        return;
    }

    if (env.phase == PHASE_SHOP) {
        bool has_enh = false;
        for (int r = 0; r < env.h_count; ++r) {
            if (env.h_rows[r][3] < 6) {
                has_enh = true;
                break;
            }
        }
        int pi_clamped = env.paidIndex < 0 ? 0 : (env.paidIndex > 6 ? 6 : env.paidIndex);
        int enh_price = env.freeEnhance ? 0 : PRICES[pi_clamped];
        bool can_enh = has_enh && (enh_price == 0 || env.coins >= enh_price);
        bool can_restock = (env.restocks > 0 && env.coins >= 100);

        // --- Joint actions (sorted by world.action_key) ---
        // Order: 03_FREE_ENHANCE < 04_DRINK_SID_XX < 04_PAID_ENHANCE_XXXX < 05_NOTE_SID_XX < 06_RESTOCK < 08_02_LEAVE
        if (can_enh && enh_price == 0) {
            env.actions[env.act_count++] = {JK_ENHANCE, 0, 0, 0, -1};
        }
        // Drinks sorted by sid ascending
        int drink_idxs[MAX_GOODS];
        int n_drinks = 0;
        int note_idxs[MAX_GOODS];
        int n_notes = 0;
        for (int i = 0; i < env.goods_count; ++i) {
            const ShopGoodC& g = env.goods[i];
            if (g.purchased || env.coins < g.price) continue;
            if (g.is_note) {
                if (!cfg.allow_buy_note) continue;
                int ni = g.note_id - 90011;
                if (ni >= 0 && ni < NUM_NOTES && env.notes[ni] < 99) {
                    note_idxs[n_notes++] = i;
                }
            } else {
                drink_idxs[n_drinks++] = i;
            }
        }
        std::sort(drink_idxs, drink_idxs + n_drinks, [&](int a, int b) {
            return env.goods[a].sid < env.goods[b].sid;
        });
        std::sort(note_idxs, note_idxs + n_notes, [&](int a, int b) {
            return env.goods[a].sid < env.goods[b].sid;
        });
        for (int k = 0; k < n_drinks; ++k) {
            const ShopGoodC& g = env.goods[drink_idxs[k]];
            int tier = (g.price == 100) ? 1 : ((g.price == 160) ? 2 : 3);
            env.actions[env.act_count++] = {JK_BUY, tier, g.price, g.role, g.sid};
        }
        if (can_enh && enh_price > 0) {
            env.actions[env.act_count++] = {JK_ENHANCE, 0, enh_price, 0, -1};
        }
        for (int k = 0; k < n_notes; ++k) {
            const ShopGoodC& g = env.goods[note_idxs[k]];
            env.actions[env.act_count++] = {JK_BUY_NOTE, g.sid + 1, g.price, g.note_id, g.sid};
        }
        if (can_restock) {
            env.actions[env.act_count++] = {JK_RESTOCK, 0, 100, 0, -1};
        }
        env.actions[env.act_count++] = {JK_LEAVE, 0, 0, 0, -1};

        // --- Pure actions (sorted by stella_sim.action_key) ---
        // Order: 03_FREE_ENHANCE < 04_PAID_ENHANCE_XXXX < 05_BUY_01_XXXX < 05_BUY_02_XXXX < 06_RESTOCK < 08_02_LEAVE
        if (can_enh) {
            env.pure_actions[env.pure_act_count++] = {PK_ENHANCE, 0, enh_price, 0, -1};
        }
        for (int t = 0; t < 2; ++t) {
            for (int j = 0; j < 3; ++j) {
                if (env.stock[t][j] > 0) {
                    if (env.coins >= DRINK_PRICES[j]) {
                        env.pure_actions[env.pure_act_count++] = {PK_BUY, j + 1, DRINK_PRICES[j], t + 1, -1};
                    }
                    break;
                }
            }
        }
        if (can_restock) {
            env.pure_actions[env.pure_act_count++] = {PK_RESTOCK, 0, 100, 0, -1};
        }
        env.pure_actions[env.pure_act_count++] = {PK_LEAVE, 0, 0, 0, -1};

        // Map joint_to_pure by (kind_name, index, price, type)
        for (int i = 0; i < env.act_count; ++i) {
            const ActionC& ja = env.actions[i];
            int target_pk = -1;
            if (ja.kind == JK_BUY) target_pk = PK_BUY;
            else if (ja.kind == JK_ENHANCE) target_pk = PK_ENHANCE;
            else if (ja.kind == JK_RESTOCK) target_pk = PK_RESTOCK;
            else if (ja.kind == JK_LEAVE) target_pk = PK_LEAVE;
            int found = -1;
            if (target_pk >= 0) {
                for (int p = 0; p < env.pure_act_count; ++p) {
                    const ActionC& pa = env.pure_actions[p];
                    if (pa.kind == target_pk && pa.index == ja.index && pa.price == ja.price && pa.type == ja.type) {
                        found = p;
                        break;
                    }
                }
            }
            env.joint_to_pure[i] = found;
        }
        return;
    }

    if (env.phase == PHASE_EVENT) {
        int note_sum = 0;
        for (int j = 0; j < NUM_NOTES; ++j) note_sum += env.notes[j];

        auto is_disabled = [&](int opt) -> bool {
            for (int d = 0; d < env.ev_disabled_count; ++d) {
                if (env.ev_disabled[d] == opt) return true;
            }
            return false;
        };

        // --- Joint EVENT actions ---
        int32_t valid_opts[MAX_EV_OPTS];
        int n_valid = 0;
        bool has_skip = false;
        for (int i = 0; i < env.ev_opt_count; ++i) {
            int opt = env.ev_options[i];
            if (is_disabled(opt)) continue;
            if (opt == 0) {
                has_skip = true;
                continue;
            }
            int cost = get_event_option_cost(opt);
            int payment = (opt == 10301) ? 5 : ((opt == 10401) ? 10 : 0);
            if ((cost == 0 || env.coins >= cost) && note_sum >= payment) {
                valid_opts[n_valid++] = opt;
            }
        }
        std::sort(valid_opts, valid_opts + n_valid);
        for (int i = 0; i < n_valid; ++i) {
            int opt = valid_opts[i];
            env.actions[env.act_count++] = {JK_EVENT_OPTION, opt, get_event_option_cost(opt), env.eventId, -1};
        }
        // CN 2.0.0 live event_policy.py parity:
        // Keep 0 in env.ev_options (for Cadenza-II pure_core state features) and keep pure_actions
        // aligned with stella_sim.legal_actions(core), while filtering JK_SKIP_EVENT when
        // strict_live_events is active, eventId is not in EVENTS_ALLOWING_SKIP, and at least one
        // non-skip EVENT_OPTION is legal (safety fallback: retain JK_SKIP_EVENT if n_valid == 0).
        const bool allow_skip_now = (!cfg.strict_live_events) || event_allows_skip(env.eventId) || (n_valid == 0);
        if (has_skip && allow_skip_now) {
            env.actions[env.act_count++] = {JK_SKIP_EVENT, 0, 0, env.eventId, -1};
        }

        // --- Pure EVENT actions (predictive + DOMINANCE, ignoring event_disabled) ---
        int pred[6];
        int n_pred = get_event_predictive_opts(env.eventId, pred);
        int cand_ids[6];
        int n_cand = 0;
        for (int i = 0; i < n_pred; ++i) {
            int oid = pred[i];
            bool in_ev_opts = false;
            for (int j = 0; j < env.ev_opt_count; ++j) {
                if (env.ev_options[j] == oid) {
                    in_ev_opts = true;
                    break;
                }
            }
            if (!in_ev_opts) continue;
            int cost = get_event_option_cost(oid);
            if (cost == 0 || env.coins >= cost) {
                cand_ids[n_cand++] = oid;
            }
        }
        int dom_w[2], dom_l[2];
        int n_dom = get_event_dominance(env.eventId, dom_w, dom_l);
        int pure_opts[6];
        int n_pure_opts = 0;
        bool pure_skip = false;
        for (int i = 0; i < n_cand; ++i) {
            int oid = cand_ids[i];
            bool removed = false;
            for (int d = 0; d < n_dom; ++d) {
                if (dom_l[d] == oid) {
                    for (int k = 0; k < n_cand; ++k) {
                        if (cand_ids[k] == dom_w[d]) {
                            removed = true;
                            break;
                        }
                    }
                }
                if (removed) break;
            }
            if (!removed) {
                if (oid == 0) pure_skip = true;
                else pure_opts[n_pure_opts++] = oid;
            }
        }
        std::sort(pure_opts, pure_opts + n_pure_opts);
        for (int i = 0; i < n_pure_opts; ++i) {
            int opt = pure_opts[i];
            env.pure_actions[env.pure_act_count++] = {PK_EVENT_OPTION, opt, get_event_option_cost(opt), env.eventId, -1};
        }
        if (pure_skip) {
            env.pure_actions[env.pure_act_count++] = {PK_SKIP_EVENT, 0, 0, env.eventId, -1};
        }

        // Map joint_to_pure
        for (int i = 0; i < env.act_count; ++i) {
            const ActionC& ja = env.actions[i];
            int target_pk = (ja.kind == JK_EVENT_OPTION) ? PK_EVENT_OPTION : PK_SKIP_EVENT;
            int found = -1;
            for (int p = 0; p < env.pure_act_count; ++p) {
                const ActionC& pa = env.pure_actions[p];
                if (pa.kind == target_pk && pa.index == ja.index && pa.price == ja.price && pa.type == ja.type) {
                    found = p;
                    break;
                }
            }
            env.joint_to_pure[i] = found;
        }
        return;
    }

    // Forced phases (for safety if inspected before drain)
    int pk = PK_ADVANCE;
    if (env.phase == PHASE_CORE) pk = PK_CONFIRM_CORE;
    else if (env.phase == PHASE_DRAW) pk = PK_GENERATE_PAGE;
    else if (env.phase == PHASE_EVENT_DRAW) pk = PK_GENERATE_EVENT;
    else if (env.phase == PHASE_SHOP_UNSEEN) pk = PK_OPEN_SHOP;
    env.pure_actions[env.pure_act_count++] = {pk, 0, 0, 0, -1};
}

// ============================================================================
// 8. State Transition Engine (exact FastJointEpisode parity)
// ============================================================================

int quality_count(int k, int nr, int nc, int rarity, PyMT19937& rng) {
    if (k < 0 || k > nr + nc) return -1;
    int raw = 0;
    if (rarity == RARITY_RARE) raw = k;
    else if (rarity == RARITY_COMMON) raw = 0;
    else {  // RARITY_REGULAR
        for (int i = 0; i < k; ++i) {
            if (bern(rng, 1, 5)) ++raw;
        }
    }
    int lo = k - nc > 0 ? k - nc : 0;
    int hi = k < nr ? k : nr;
    if (lo > hi) return -1;
    if (raw < lo) raw = lo;
    if (raw > hi) raw = hi;
    return raw;
}

void new_draw_inplace(int32_t* pool, int plen, int k, PyMT19937& rng) {
    if (k > 0 && k < plen) {
        for (int j = 0; j < k; ++j) {
            int v = rng.randrange(j, plen);
            std::swap(pool[j], pool[v]);
        }
    }
}

bool step_regular_page(SimEnv& env) {
    int role = 1;
    if (env.src_roleMode == MODE_MAIN) {
        role = 1;
    } else if (env.src_roleMode == MODE_BOUND) {
        role = env.src_boundRole;
    } else {  // MODE_ANY
        int32_t weights[3];
        for (int r = 1; r <= 3; ++r) {
            int c = 0;
            for (int i = 0; i < env.h_count; ++i) {
                if (env.h_rows[i][0] == r) c += env.h_rows[i][4];
            }
            int tau = (r == 1) ? 6 : 5;
            int diff = tau - c;
            if (diff < 0) diff = 0;
            if (diff > 4) diff = 4;
            int w = 30 * diff - 10;
            if (w < 1) w = 1;
            if (w > 100) w = 100;
            weights[r - 1] = ((r == 1) ? 4 : 3) * w;
        }
        role = weighted_int32(env.core_rng, weights, 3) + 1;
    }

    int c = 0, u = 0;
    int old_r_cnt = 0, old_c_cnt = 0;
    int32_t old_r_exp[36][4];
    int32_t old_c_exp[36][4];
    for (int i = 0; i < env.h_count; ++i) {
        const int32_t* r = env.h_rows[i];
        if (r[0] != role) continue;
        c += r[4];
        if (r[3] < 6) {
            u += r[4];
            if (r[1] == 1) {
                for (int m = 0; m < r[4]; ++m) {
                    old_r_exp[old_r_cnt][0] = r[0];
                    old_r_exp[old_r_cnt][1] = r[1];
                    old_r_exp[old_r_cnt][2] = r[2];
                    old_r_exp[old_r_cnt][3] = r[3];
                    ++old_r_cnt;
                }
            } else {
                for (int m = 0; m < r[4]; ++m) {
                    old_c_exp[old_c_cnt][0] = r[0];
                    old_c_exp[old_c_cnt][1] = r[1];
                    old_c_exp[old_c_cnt][2] = r[2];
                    old_c_exp[old_c_cnt][3] = r[3];
                    ++old_c_cnt;
                }
            }
        }
    }

    int pi_r = 2 * role - 2;
    int pi_c = 2 * role - 1;
    int nr = env.pool_len[pi_r];
    int nc = env.pool_len[pi_c];

    if (c - u >= 10 || u + nr + nc < 3) {
        env.runtime_error = 1;
        return false;
    }

    int tau = (role == 1) ? 6 : 5;
    int qn = 1, qd = 1;
    if (c <= 1) { qn = 0; qd = 1; }
    else if (c <= 3) { qn = 1; qd = 2; }
    else if (c < tau) { qn = 3; qd = 4; }
    else { qn = 1; qd = 1; }

    int old_draws = 0;
    for (int t = 0; t < 3; ++t) {
        if (bern(env.core_rng, qn, qd)) ++old_draws;
    }
    int old_n = (u < old_draws) ? u : old_draws;
    int new_n = 3 - old_n;

    if (new_n > nr + nc || old_n > old_r_cnt + old_c_cnt) {
        env.runtime_error = 1;
        return false;
    }

    int kr = quality_count(new_n, nr, nc, env.src_rarity, env.core_rng);
    int ko = quality_count(old_n, old_r_cnt, old_c_cnt, env.src_rarity, env.core_rng);
    if (kr < 0 || ko < 0 || kr > nr || (new_n - kr) > nc || ko > old_r_cnt || (old_n - ko) > old_c_cnt) {
        env.runtime_error = 1;
        return false;
    }

    new_draw_inplace(env.pools[pi_r], nr, kr, env.core_rng);
    new_draw_inplace(env.pools[pi_c], nc, new_n - kr, env.core_rng);

    int oc = 0;
    uint8_t P = env.P;
    uint8_t Q = env.Q;

    auto push_new = [&](int qual, int target, int idx1) {
        int grade;
        if (!P && bern(env.core_rng, 49, 100)) {
            grade = 1; P = 1;
        } else if (env.h >= 10) {
            grade = 2; P = 0; Q = 0;
        } else if (Q) {
            grade = 3; P = 0; Q = 0;
        } else if (bern(env.core_rng, 1, 3)) {
            grade = 2; P = 0; Q = 1;
        } else {
            grade = 3; P = 0; Q = 0;
        }
        env.offer[oc][0] = 1;
        env.offer[oc][1] = role;
        env.offer[oc][2] = qual;
        env.offer[oc][3] = target;
        env.offer[oc][4] = 0;
        env.offer[oc][5] = grade;
        env.offer[oc][6] = idx1;
        ++oc;
    };

    for (int j = 0; j < kr; ++j) push_new(1, env.pools[pi_r][j], j + 1);
    for (int j = 0; j < new_n - kr; ++j) push_new(2, env.pools[pi_c][j], j + 1);
    if (env.h >= 10) Q = 0;

    auto push_old_sub = [&](const int32_t (*exp_rows)[4], int exp_len, int k_pick) {
        if (k_pick <= 0) return;
        int idxs[3];
        env.core_rng.sample_indices(exp_len, k_pick, idxs);
        // exp_rows is already sorted lexicographically; sorting picked indices sorts the tuples!
        std::sort(idxs, idxs + k_pick);
        for (int m = 0; m < k_pick; ++m) {
            const int32_t* r = exp_rows[idxs[m]];
            env.offer[oc][0] = 0;
            env.offer[oc][1] = r[0];
            env.offer[oc][2] = r[1];
            env.offer[oc][3] = r[2];
            env.offer[oc][4] = r[3];
            env.offer[oc][5] = r[3] + 1;
            env.offer[oc][6] = 0;
            ++oc;
        }
    };

    push_old_sub(old_r_exp, old_r_cnt, ko);
    push_old_sub(old_c_exp, old_c_cnt, old_n - ko);

    env.phase = PHASE_PAGE;
    env.offer_count = oc;
    env.P = P;
    env.Q = Q;
    return true;
}

void step_select(SimEnv& env, int index1) {
    const int32_t* c = env.offer[index1 - 1];
    if (c[0] == 1) {
        int pi = 2 * (c[1] - 1) + (c[2] - 1);
        int j = c[6] - 1;
        int plen = env.pool_len[pi];
        env.pools[pi][j] = env.pools[pi][plen - 1];
        env.pool_len[pi] = plen - 1;
        hist_change(env, c[1], c[2], c[3], c[5], 1);
        if (c[5] == 3) env.h += 1;
        if (env.h >= 10) env.Q = 0;
    } else {
        hist_change(env, c[1], c[2], c[3], c[4], -1);
        hist_change(env, c[1], c[2], c[3], c[5], 1);
    }
    env.phase = (env.src_returnPhase == RET_ADVANCE) ? PHASE_ADVANCE
              : ((env.src_returnPhase == RET_SHOP) ? PHASE_SHOP : PHASE_END);
    env.has_source = 0;
    env.offer_count = 0;
    env.brew_cache_valid = 0;
}

bool step_enhance(SimEnv& env, int price) {
    env.coins -= price;
    bool was_free = (env.freeEnhance != 0);
    env.freeEnhance = 0;
    if (!was_free) {
        env.paidIndex = (env.paidIndex + 1 < 6) ? (env.paidIndex + 1) : 6;
    }
    env.has_source = 1;
    env.src_rarity = RARITY_REGULAR;
    env.src_roleMode = MODE_ANY;
    env.src_boundRole = 0;
    env.src_returnPhase = RET_SHOP;
    env.src_rerollAllowed = 0;

    int32_t eligible[36][4];
    int el_cnt = 0;
    for (int i = 0; i < env.h_count; ++i) {
        const int32_t* r = env.h_rows[i];
        if (r[3] < 6) {
            for (int m = 0; m < r[4]; ++m) {
                eligible[el_cnt][0] = r[0];
                eligible[el_cnt][1] = r[1];
                eligible[el_cnt][2] = r[2];
                eligible[el_cnt][3] = r[3];
                ++el_cnt;
            }
        }
    }
    if (el_cnt <= 0) {
        env.runtime_error = 1;
        return false;
    }
    int k_pick = el_cnt < 3 ? el_cnt : 3;
    int idxs[3];
    env.core_rng.sample_indices(el_cnt, k_pick, idxs);
    std::sort(idxs, idxs + k_pick);

    // Exact reduced fraction for _enhance_prob(gE, fE):
    // g >= 5 -> 0/1; f=0 -> 3/10; f=1 -> 3/5; f=2 -> 9/10; f>=3 -> 1/1
    int p_num = 0, p_den = 1;
    if (env.gE < 5) {
        if (env.fE == 0) { p_num = 3; p_den = 10; }
        else if (env.fE == 1) { p_num = 3; p_den = 5; }
        else if (env.fE == 2) { p_num = 9; p_den = 10; }
        else { p_num = 1; p_den = 1; }
    }
    bool b = bern(env.core_rng, p_num, p_den);

    // Update latent (gE, fE)
    int ng = b ? (env.gE + 1) : env.gE;
    int nf = b ? 0 : (env.fE + 1 < 3 ? env.fE + 1 : 3);
    if (ng >= 5) { ng = 5; nf = 0; }
    env.gE = ng;
    env.fE = nf;

    // Visible bonus observation: None (-1) if all picked have level == 5, else 0/1
    bool all_lv5 = true;
    for (int m = 0; m < k_pick; ++m) {
        if (eligible[idxs[m]][3] != 5) {
            all_lv5 = false;
            break;
        }
    }
    int obs_b = all_lv5 ? -1 : (b ? 1 : 0);

    // Update eBel[21]
    double next_bel[BELIEF_DIM];
    std::memset(next_bel, 0, sizeof(next_bel));
    double total = 0.0;
    for (int bi = 0; bi < BELIEF_DIM; ++bi) {
        double prior = env.eBel[bi];
        if (prior <= 0.0) continue;
        int gg, ff;
        idx_to_gf(bi, gg, ff);
        double p = (gg >= 5) ? 0.0 : (static_cast<double>(3 * (ff + 1) < 10 ? 3 * (ff + 1) : 10) / 10.0);
        if (obs_b != 1 && (1.0 - p) > 0.0) {
            int ngg = gg;
            int nff = (ff + 1 < 3) ? (ff + 1) : 3;
            if (ngg >= 5) { ngg = 5; nff = 0; }
            double w = prior * (1.0 - p);
            next_bel[gf_to_idx(ngg, nff)] += w;
            total += w;
        }
        if (obs_b != 0 && p > 0.0) {
            int ngg = gg + 1;
            int nff = 0;
            if (ngg >= 5) { ngg = 5; nff = 0; }
            double w = prior * p;
            next_bel[gf_to_idx(ngg, nff)] += w;
            total += w;
        }
    }
    if (total > 0.0) {
        for (int bi = 0; bi < BELIEF_DIM; ++bi) env.eBel[bi] = next_bel[bi] / total;
    }

    env.phase = PHASE_ENHANCE_PAGE;
    env.offer_count = k_pick;
    for (int m = 0; m < k_pick; ++m) {
        const int32_t* r = eligible[idxs[m]];
        int new_lv = r[3] + 1 + (b ? 1 : 0);
        if (new_lv > 6) new_lv = 6;
        env.offer[m][0] = 0;
        env.offer[m][1] = r[0];
        env.offer[m][2] = r[1];
        env.offer[m][3] = r[2];
        env.offer[m][4] = r[3];
        env.offer[m][5] = new_lv;
        env.offer[m][6] = 0;
    }
    return true;
}

void step_advance(SimEnv& env, const BatchConfig& cfg) {
    int before_node = env.node;
    int before_k = env.k;
    int gf_lat = gf_to_idx(env.gC, env.fC);
    const CoinPathList& plist = global_coin_paths().get(before_node, before_k, gf_lat);
    int chosen_idx = weighted_int64(env.core_rng, plist.int_weights.data(), static_cast<int>(plist.int_weights.size()));
    const CoinPathRow& chosen = plist.rows[chosen_idx];

    // Update cBel[21] conditioned on chosen.desc
    double next_bel[BELIEF_DIM];
    std::memset(next_bel, 0, sizeof(next_bel));
    double total = 0.0;
    for (int bi = 0; bi < BELIEF_DIM; ++bi) {
        double prior = env.cBel[bi];
        if (prior <= 0.0) continue;
        const CoinPathList& bp = global_coin_paths().get(before_node, before_k, bi);
        for (const auto& row : bp.rows) {
            if (row.desc == chosen.desc) {
                double w = prior * row.prob_d;
                next_bel[gf_to_idx(row.next_g, row.next_f)] += w;
                total += w;
            }
        }
    }
    if (total > 0.0) {
        for (int bi = 0; bi < BELIEF_DIM; ++bi) env.cBel[bi] = next_bel[bi] / total;
    }

    env.node = chosen.desc.node;
    env.floor = chosen.desc.floor;
    env.k = chosen.desc.k;
    env.phase = chosen.desc.phase;
    env.coins += chosen.desc.money;
    env.gC = chosen.next_g;
    env.fC = chosen.next_f;

    if (env.phase == PHASE_DRAW) {
        env.has_source = 1;
        env.src_rarity = RARITY_REGULAR;
        env.src_roleMode = MODE_ANY;
        env.src_boundRole = 0;
        env.src_returnPhase = RET_ADVANCE;
        env.src_rerollAllowed = 1;
    } else if (env.phase == PHASE_SHOP_UNSEEN) {
        env.shopOrdinal = chosen.desc.shop;
        env.firstInitial = (chosen.desc.shop == 1) ? 1 : 0;
        env.paidIndex = 0;
        std::memset(env.stock, 0, sizeof(env.stock));
        env.shopReturnPhase = RET_ADVANCE;
    }

    // Trigger battle notes for every BATTLE traversed in ROUTE[before_node-1 .. env.node-2]
    for (int ri = before_node - 1; ri < env.node - 1; ++ri) {
        if (ROUTE_KIND[ri] == 0) {
            run_battle_notes(env, cfg, ROUTE_FLOOR[ri]);
        }
    }
}

void step_generate_event(SimEnv& env) {
    int32_t elig_eids[28];
    int32_t elig_w[28];
    int n_elig = 0;
    for (int i = 0; i < 28; ++i) {
        int eid = 101 + i;
        if (EVENT_WEIGHTS[i] > 0 && (((env.seen_mask >> i) & 1u) == 0 || eid == 121)) {
            elig_eids[n_elig] = eid;
            elig_w[n_elig] = EVENT_WEIGHTS[i];
            ++n_elig;
        }
    }
    int eid;
    if (env.floor < 5 && ((env.seen_mask >> (105 - 101)) & 1u) == 0 && bern(env.core_rng, 2, 3)) {
        eid = 105;
    } else {
        eid = elig_eids[weighted_int32(env.core_rng, elig_w, n_elig)];
    }

    env.phase = PHASE_EVENT;
    env.eventId = eid;
    if (eid != 121) env.seen_mask |= (1u << (eid - 101));

    // actual_event_menu(eid, note_rng)
    env.ev_opt_count = 0;
    if (eid == 107 || eid == 108) {
        int picked[2];
        env.note_rng.sample_indices(7, 2, picked);
        if (picked[0] > picked[1]) std::swap(picked[0], picked[1]);
        env.ev_options[env.ev_opt_count++] = eid * 100 + picked[0] + 1;
        env.ev_options[env.ev_opt_count++] = eid * 100 + picked[1] + 1;
        env.ev_options[env.ev_opt_count++] = eid * 100 + 8;
        if (eid == 108) env.ev_options[env.ev_opt_count++] = 10809;
        env.ev_options[env.ev_opt_count++] = 0;
    } else if (eid == 114 || eid == 115 || eid == 116) {
        env.ev_options[env.ev_opt_count++] = eid * 100 + 3;
        env.ev_options[env.ev_opt_count++] = 0;
    } else {
        int n_nz = EVENT_NUM_NONZERO_OPTS[eid - 101];
        for (int j = 1; j <= n_nz; ++j) {
            env.ev_options[env.ev_opt_count++] = eid * 100 + j;
        }
        env.ev_options[env.ev_opt_count++] = 0;
    }
    env.ev_disabled_count = 0;
    env.event_option_cnt = -1;
}

void step_generate_shelf(SimEnv& env, const BatchConfig& cfg, int cause, int restocks_before) {
    env.shelf_generation += 1;
    env.shelf_cause = cause;

    int uv[2];
    env.note_rng.sample_indices(10, 2, uv);
    int y = (uv[0] < 6) ? 1 : 0;
    int big = (uv[1] < 8) ? 1 : 0;
    int x = 0;
    for (int t = 0; t < 4; ++t) {
        if (bern(env.note_rng, 65 - 5 * y, 100)) ++x;
    }
    if (x > 2) x = 2;

    int first = (env.shopOrdinal == 1) ? 1 : 0;
    int general = 2 - first + x;
    int main_cnt = first + y;
    int note_count = 8 - general - main_cnt;

    int identities[8];
    int quantities[8];
    for (int j = 0; j < note_count; ++j) {
        identities[j] = cfg.drop_nids[env.note_rng.randrange(cfg.n_D)];
        quantities[j] = 5;
    }
    if (big && note_count > 0) {
        bool first_restock = (cause == CAUSE_RESTOCK && restocks_before == 2);
        int32_t lw[8];
        for (int j = 0; j < note_count; ++j) {
            int coord = identities[j] - 90011;
            lw[j] = (first_restock && coord == 2) ? 3 : 2;
        }
        int big_idx = weighted_int32(env.note_rng, lw, note_count);
        quantities[big_idx] = 15;
    }

    bool middle_initial = (cause == CAUSE_INITIAL && (env.shopOrdinal == 2 || env.shopOrdinal == 3));
    int half_count = 0;
    for (int t = 0; t < 3; ++t) {
        if (bern(env.note_rng, middle_initial ? 3 : 7, middle_initial ? 4 : 10)) ++half_count;
    }
    if (half_count > 2) half_count = 2;

    int discounted[4];
    env.note_rng.sample_indices(8, 4, discounted);
    int half_pos[2];
    env.note_rng.sample_indices(4, half_count, half_pos);

    uint8_t disc_mask = 0;
    uint8_t half_mask = 0;
    for (int i = 0; i < 4; ++i) disc_mask |= static_cast<uint8_t>(1u << discounted[i]);
    for (int i = 0; i < half_count; ++i) half_mask |= static_cast<uint8_t>(1u << discounted[half_pos[i]]);

    std::memset(env.stock, 0, sizeof(env.stock));
    env.goods_count = 8;
    for (int sid = 0; sid < 8; ++sid) {
        int tier = ((half_mask >> sid) & 1u) ? 0 : (((disc_mask >> sid) & 1u) ? 1 : 2);
        ShopGoodC& g = env.goods[sid];
        g.sid = sid;
        g.generation = env.shelf_generation;
        g.cause = cause;
        g.purchased = 0;
        if (sid < general + main_cnt) {
            int role = (sid < general) ? 1 : 2;
            env.stock[role - 1][tier] += 1;
            g.is_note = 0;
            g.note_id = 0;
            g.quantity = 1;
            g.base_price = 200;
            g.price = DRINK_PRICES[tier];
            g.role = role;
        } else {
            int j = sid - general - main_cnt;
            int qty = quantities[j];
            int base_p = (qty == 15) ? 400 : 90;
            int mult = (tier == 0) ? 50 : ((tier == 1) ? 80 : 100);
            g.is_note = 1;
            g.note_id = identities[j];
            g.quantity = qty;
            g.base_price = base_p;
            g.price = (base_p * mult) / 100;
            g.role = 0;
        }
    }

    env.phase = PHASE_SHOP;
    env.firstInitial = 0;
    env.offer_count = 0;
    env.has_source = 0;
    if (env.shopOrdinal == 4) {
        env.shopReturnPhase = RET_END;
    }
}

bool drain_forced(SimEnv& env, const BatchConfig& cfg) {
    if (env.runtime_error != 0) return false;
    while (env.phase == PHASE_ADVANCE || env.phase == PHASE_CORE ||
           env.phase == PHASE_DRAW || env.phase == PHASE_EVENT_DRAW ||
           env.phase == PHASE_SHOP_UNSEEN) {
        if (env.phase == PHASE_SHOP_UNSEEN) {
            step_generate_shelf(env, cfg, CAUSE_INITIAL, env.restocks);
        } else if (env.phase == PHASE_ADVANCE) {
            step_advance(env, cfg);
        } else if (env.phase == PHASE_CORE) {
            env.phase = PHASE_ADVANCE;
        } else if (env.phase == PHASE_DRAW) {
            if (!step_regular_page(env)) return false;
        } else if (env.phase == PHASE_EVENT_DRAW) {
            step_generate_event(env);
        }
    }
    recompute_legal_actions(env, cfg);
    return env.runtime_error == 0;
}

void step_event_action(SimEnv& env, const BatchConfig& cfg, const ActionC& act) {
    int eid = env.eventId;
    int opt = act.index;
    if (act.kind == JK_EVENT_OPTION && (eid == 114 || eid == 115 || eid == 116) && opt != eid * 100 + 3) {
        // Wrong quiz option -> disable and stay in EVENT phase!
        if (env.ev_disabled_count < MAX_EV_OPTS) {
            env.ev_disabled[env.ev_disabled_count++] = opt;
            std::sort(env.ev_disabled, env.ev_disabled + env.ev_disabled_count);
        }
        return;
    }

    if (act.kind == JK_SKIP_EVENT) {
        env.phase = PHASE_ADVANCE;
        env.eventId = 0;
        env.ev_opt_count = 0;
    } else {
        // Build event_branches(eid, opt, event_option_cnt)
        struct Branch {
            Frac64 p;
            int coin_delta;
            int rarity;  // 0=none, 1=regular, 2=common, 3=rare
            int scope;   // -1=none, 0=party, 1=main, 2=support_random
            int note_payment;
            int specified_note;
            int specified_count;
            int random_note_count;
        };
        EventOutcome ocs[4];
        int n_oc = 0;
        if (opt == 10502 && env.event_option_cnt >= 0 && env.event_option_cnt <= 2) {
            if (env.event_option_cnt == 0) {
                ocs[0] = {3, 10, 650, 0, -1};
                ocs[1] = {7, 10, -200, 0, -1};
                n_oc = 2;
            } else if (env.event_option_cnt == 1) {
                ocs[0] = {13, 20, 650, 0, -1};
                ocs[1] = {7, 20, -200, 0, -1};
                n_oc = 2;
            } else {
                ocs[0] = {1, 1, 650, 0, -1};
                n_oc = 1;
            }
        } else {
            n_oc = get_event_outcomes(opt, ocs);
        }

        int note_pay = (opt == 10301) ? 5 : ((opt == 10401) ? 10 : 0);
        bool is_spec = (opt >= 10701 && opt <= 10707) || (opt >= 10801 && opt <= 10807);
        int spec_note = is_spec ? (90010 + (opt % 100)) : 0;
        int spec_cnt = is_spec ? ((eid == 107) ? 5 : 10) : 0;
        int rand_cnt = (opt == 10808 || opt == 11403) ? 10 :
                       ((opt == 10708 || opt == 12001 || opt == 12702) ? 5 : 0);

        Branch branches[8];
        Frac64 probs[8];
        int n_br = 0;
        for (int i = 0; i < n_oc; ++i) {
            if (ocs[i].n == 0) continue;
            Frac64 fp(ocs[i].n, ocs[i].d);
            if (opt == 12002) {
                Frac64 half = fp * Frac64(1, 2);
                branches[n_br] = {half, ocs[i].delta, ocs[i].rarity, ocs[i].scope, note_pay, spec_note, spec_cnt, 0};
                probs[n_br] = half;
                ++n_br;
                branches[n_br] = {half, ocs[i].delta, ocs[i].rarity, ocs[i].scope, note_pay, spec_note, spec_cnt, 5};
                probs[n_br] = half;
                ++n_br;
            } else {
                branches[n_br] = {fp, ocs[i].delta, ocs[i].rarity, ocs[i].scope, note_pay, spec_note, spec_cnt, rand_cnt};
                probs[n_br] = fp;
                ++n_br;
            }
        }

        int bi = weighted_fractions(env.core_rng, probs, n_br);
        const Branch& br = branches[bi];

        env.phase = PHASE_ADVANCE;
        env.eventId = 0;
        env.ev_opt_count = 0;
        env.coins += br.coin_delta;
        if (br.rarity != 0) {
            env.phase = PHASE_DRAW;
            env.has_source = 1;
            env.src_rarity = (br.rarity == 1) ? RARITY_REGULAR : ((br.rarity == 2) ? RARITY_COMMON : RARITY_RARE);
            if (br.scope == 2) {  // support_random
                env.src_roleMode = MODE_BOUND;
                env.src_boundRole = 2 + env.core_rng.randrange(2);
            } else {
                env.src_roleMode = (br.scope == 1) ? MODE_MAIN : MODE_ANY;
                env.src_boundRole = 0;
            }
            env.src_returnPhase = RET_ADVANCE;
            env.src_rerollAllowed = 1;
        }
        if (br.note_payment > 0) {
            spend_notes(env, br.note_payment);
        }
        if (br.specified_count > 0) {
            int ni = br.specified_note - 90011;
            if (ni >= 0 && ni < NUM_NOTES) env.notes[ni] += br.specified_count;
        }
        if (br.random_note_count > 0) {
            for (int r = 0; r < br.random_note_count; ++r) {
                int coord = draw_note_type(env, cfg, false, env.note_rng);
                env.notes[coord] += 1;
            }
        }
    }

    env.ev_disabled_count = 0;
    env.event_option_cnt = -1;
}

bool step_env_single(SimEnv& env, const BatchConfig& cfg, int chosen_idx) {
    if (env.runtime_error != 0) return false;
    if (env.phase == PHASE_END) return true;
    if (chosen_idx < 0 || chosen_idx >= env.act_count) return false;

    const ActionC act = env.actions[chosen_idx];
    if (act.kind == JK_EVENT_OPTION || act.kind == JK_SKIP_EVENT) {
        step_event_action(env, cfg, act);
    } else if (act.kind == JK_BUY_NOTE) {
        int sid = act.sid;
        for (int i = 0; i < env.goods_count; ++i) {
            if (env.goods[i].sid == sid && !env.goods[i].purchased) {
                env.coins -= env.goods[i].price;
                int ni = env.goods[i].note_id - 90011;
                if (ni >= 0 && ni < NUM_NOTES) env.notes[ni] += env.goods[i].quantity;
                env.goods[i].purchased = 1;
                break;
            }
        }
    } else if (act.kind == JK_BUY) {
        int sid = act.sid;
        env.stock[act.type - 1][act.index - 1] -= 1;
        env.coins -= act.price;
        env.phase = PHASE_DRAW;
        env.offer_count = 0;
        env.has_source = 1;
        env.src_rarity = RARITY_REGULAR;
        env.src_roleMode = (act.type == 2) ? MODE_MAIN : MODE_ANY;
        env.src_boundRole = 0;
        env.src_returnPhase = RET_SHOP;
        env.src_rerollAllowed = 1;
        for (int i = 0; i < env.goods_count; ++i) {
            if (env.goods[i].sid == sid && !env.goods[i].purchased) {
                env.goods[i].purchased = 1;
                break;
            }
        }
    } else if (act.kind == JK_RESTOCK) {
        int remaining = env.restocks;
        env.coins -= 100;
        env.restocks = remaining - 1;
        step_generate_shelf(env, cfg, CAUSE_RESTOCK, remaining);
    } else if (act.kind == JK_SELECT) {
        step_select(env, act.index);
    } else if (act.kind == JK_REROLL) {
        env.coins -= 40;
        env.phase = PHASE_DRAW;
        env.offer_count = 0;
    } else if (act.kind == JK_ENHANCE) {
        if (!step_enhance(env, act.price)) return false;
    } else if (act.kind == JK_LEAVE) {
        env.phase = (env.shopReturnPhase == RET_ADVANCE) ? PHASE_ADVANCE
                  : ((env.shopReturnPhase == RET_SHOP) ? PHASE_SHOP : PHASE_END);
        std::memset(env.stock, 0, sizeof(env.stock));
        env.offer_count = 0;
        env.has_source = 0;
        env.paidIndex = 0;
        env.firstInitial = 0;
    }

    if (!drain_forced(env, cfg)) return false;
    env.steps += 1;
    return true;
}

// ============================================================================
// 9. Direct In-Place Feature Encoders (zero copy from SimEnv -> output buffers)
// ============================================================================

inline void write_card(float* dst, const int32_t* card) {
    int is_new = card[0];
    int role = card[1];
    int quality = card[2];
    int target = card[3];
    int old_lv = card[4];
    int level = card[5];
    int index = card[6];

    dst[0] = 1.0f;
    dst[1] = static_cast<float>(is_new);
    if (role >= 1 && role <= 3) dst[2 + (role - 1)] = 1.0f;
    if (quality >= 1 && quality <= 2) dst[5 + (quality - 1)] = 1.0f;
    if (target >= 0 && target <= 6) dst[7 + target] = 1.0f;
    if (old_lv >= 0 && old_lv <= 6) dst[14 + old_lv] = 1.0f;
    if (level >= 0 && level <= 6) dst[21 + level] = 1.0f;
    int eff_gain = (target < level ? target : level) - (target < old_lv ? target : old_lv);
    int def_after = target > level ? (target - level) : 0;
    dst[28] = static_cast<float>(static_cast<double>(index) / 9.0);
    dst[29] = static_cast<float>(static_cast<double>(eff_gain) / 6.0);
    dst[30] = static_cast<float>(static_cast<double>(def_after) / 6.0);
}

void encode_pure_env(const SimEnv& env, float* out_rows) {
    int pure_act_count = env.pure_act_count;
    if (pure_act_count <= 0) {
        std::memset(out_rows, 0, PURE_FEATURE_DIM * sizeof(float));
        return;
    }

    float base[PURE_STATE_DIM];
    std::memset(base, 0, sizeof(base));

    int h_hist[6][7];
    int p_hist[6][7];
    int h_sum[6][5];
    std::memset(h_hist, 0, sizeof(h_hist));
    std::memset(p_hist, 0, sizeof(p_hist));
    std::memset(h_sum, 0, sizeof(h_sum));

    int current_score = 0;
    for (int r = 0; r < env.h_count; ++r) {
        const int32_t* hr = env.h_rows[r];
        int role = hr[0], quality = hr[1], target = hr[2], level = hr[3], count = hr[4];
        int i = 2 * (role - 1) + (quality - 1);
        base[i * 42 + target * 6 + (level - 1)] += static_cast<float>(static_cast<double>(count) / 9.0);
        h_hist[i][target] += count;
        int eff = target < level ? target : level;
        int def = target > level ? (target - level) : 0;
        current_score += eff * count;
        h_sum[i][0] += count;
        h_sum[i][1] += count * level;
        h_sum[i][2] += count * eff;
        h_sum[i][3] += count * def;
        if (target > level) h_sum[i][4] += count;
    }

    float p_summary[6][3];
    for (int i = 0; i < 6; ++i) {
        int cnt = env.pool_len[i];
        int subtotal = 0;
        int off = POOL_OFFSETS[i];
        for (int j = 0; j < cnt; ++j) {
            int t = env.pools[i][j];
            p_hist[i][t] += 1;
            subtotal += t;
            base[252 + (off + j) * 2 + 0] = static_cast<float>(static_cast<double>(t) / 6.0);
            base[252 + (off + j) * 2 + 1] = 1.0f;
        }
        int denom = cnt > 1 ? cnt : 1;
        p_summary[i][0] = static_cast<float>(static_cast<double>(subtotal) / 54.0);
        p_summary[i][1] = static_cast<float>(static_cast<double>(cnt) / 9.0);
        p_summary[i][2] = static_cast<float>((static_cast<double>(subtotal) / static_cast<double>(denom)) / 6.0);
    }

    for (int i = 0; i < 6; ++i) {
        for (int t = 0; t < 7; ++t) {
            base[324 + i * 7 + t] = static_cast<float>(static_cast<double>(h_hist[i][t] + p_hist[i][t]) / 9.0);
        }
    }

    // event_posterior [366:390] & coin_posterior [390:438]
    for (int bi = 0; bi < BELIEF_DIM; ++bi) {
        int g, f;
        idx_to_gf(bi, g, f);
        if (env.eBel[bi] > 0.0) {
            base[366 + g * 4 + f] = static_cast<float>(env.eBel[bi]);
        }
        if (env.cBel[bi] > 0.0) {
            base[390 + (g * 4 + f) * 2] = static_cast<float>(env.cBel[bi]);
        }
    }

    if (env.phase >= 0 && env.phase < 10) base[438 + env.phase] = 1.0f;

    base[448] = static_cast<float>(static_cast<double>(env.node) / 46.0);
    base[449] = static_cast<float>(static_cast<double>(env.floor) / 20.0);
    base[450] = static_cast<float>(static_cast<double>(env.shopOrdinal) / 4.0);
    base[451] = static_cast<float>(static_cast<double>(46 - env.node) / 46.0);
    base[452] = static_cast<float>(static_cast<double>(20 - env.floor) / 20.0);

    if (env.shopReturnPhase >= 0 && env.shopReturnPhase < 3) base[453 + env.shopReturnPhase] = 1.0f;

    double abs_coins = std::fabs(static_cast<double>(env.coins));
    double log_w = std::copysign(std::log1p(abs_coins), static_cast<double>(env.coins)) / 10.0;
    base[456] = static_cast<float>(static_cast<double>(env.coins) / 2000.0);
    base[457] = static_cast<float>(log_w);
    base[458] = static_cast<float>(env.freeEnhance);
    base[459] = static_cast<float>(static_cast<double>(env.paidIndex) / 6.0);
    base[460] = static_cast<float>(static_cast<double>(env.stock[0][0]) / 8.0);
    base[461] = static_cast<float>(static_cast<double>(env.stock[0][1]) / 8.0);
    base[462] = static_cast<float>(static_cast<double>(env.stock[0][2]) / 8.0);
    base[463] = static_cast<float>(static_cast<double>(env.stock[1][0]) / 8.0);
    base[464] = static_cast<float>(static_cast<double>(env.stock[1][1]) / 8.0);
    base[465] = static_cast<float>(static_cast<double>(env.stock[1][2]) / 8.0);
    base[466] = static_cast<float>(static_cast<double>(env.restocks) / 2.0);
    base[467] = static_cast<float>(env.firstInitial);
    int pi_clamped = env.paidIndex < 0 ? 0 : (env.paidIndex > 6 ? 6 : env.paidIndex);
    base[468] = static_cast<float>(static_cast<double>(PRICES[pi_clamped]) / 740.0);

    base[469] = static_cast<float>(env.P);
    base[470] = static_cast<float>(env.Q);
    base[471] = static_cast<float>(static_cast<double>(env.h) / 10.0);

    int oc = env.offer_count < 3 ? env.offer_count : 3;
    for (int i = 0; i < oc; ++i) {
        write_card(base + 472 + i * 31, env.offer[i]);
    }

    if (env.has_source) {
        base[565] = 1.0f;
        base[566 + env.src_rarity] = 1.0f;
        base[569 + env.src_roleMode] = 1.0f;
        base[572 + env.src_boundRole] = 1.0f;
        base[576 + env.src_returnPhase] = 1.0f;
        base[579] = static_cast<float>(env.src_rerollAllowed);
    }

    for (int i = 0; i < 28; ++i) {
        if ((env.seen_mask >> i) & 1u) base[580 + i] = 1.0f;
    }

    if (env.eventId == 0) {
        base[608] = 1.0f;
    } else if (env.eventId >= 101 && env.eventId <= 128) {
        base[609 + (env.eventId - 101)] = 1.0f;
    }

    for (int i = 0; i < env.ev_opt_count; ++i) {
        int idx = find_option_index(env.ev_options[i]);
        if (idx >= 0) base[637 + idx] = 1.0f;
    }

    base[724] = static_cast<float>(static_cast<double>(env.k) / 4.0);
    base[725] = 0.0f;

    base[726] = static_cast<float>(static_cast<double>(env.cap) / 144.0);
    base[727] = static_cast<float>(static_cast<double>(current_score) / 144.0);
    base[728] = static_cast<float>(static_cast<double>(env.cap - current_score) / 144.0);

    constexpr double H_SCALE[5] = {9.0, 54.0, 54.0, 54.0, 9.0};
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 5; ++j) {
            base[729 + i * 8 + j] = static_cast<float>(static_cast<double>(h_sum[i][j]) / H_SCALE[j]);
        }
        for (int j = 0; j < 3; ++j) {
            base[729 + i * 8 + 5 + j] = p_summary[i][j];
        }
    }

    for (int i = 0; i < 16; ++i) {
        double thr = static_cast<double>(AFFORD_THRESHOLDS[i]);
        base[777 + i * 2 + 0] = (static_cast<double>(env.coins) >= thr) ? 1.0f : 0.0f;
        base[777 + i * 2 + 1] = static_cast<float>(clamp_d((static_cast<double>(env.coins) - thr) / 500.0, -3.0, 3.0));
    }

    // preferred_idx & common_prior
    int preferred_idx = 0;
    if (env.phase == PHASE_PAGE || env.phase == PHASE_ENHANCE_PAGE) {
        bool found = false;
        int best_k0 = 0, best_k1 = 0, best_k2 = 0, best_k3 = 0;
        for (int i = 0; i < pure_act_count; ++i) {
            if (env.pure_actions[i].kind != PK_SELECT) continue;
            int a_index = env.pure_actions[i].index;
            const int32_t* c = env.offer[a_index - 1];
            int is_new = c[0], target = c[3], old_lv = c[4], level = c[5];
            int k0 = (target < level ? target : level) - (target < old_lv ? target : old_lv);
            int k1 = target > 0 ? 1 : 0;
            int k2 = (target > level ? (target - level) : 0) * (is_new ? 1 : 0);
            int k3 = -a_index;
            if (!found || k0 > best_k0 ||
                (k0 == best_k0 && (k1 > best_k1 ||
                (k1 == best_k1 && (k2 > best_k2 ||
                (k2 == best_k2 && k3 > best_k3)))))) {
                found = true;
                best_k0 = k0; best_k1 = k1; best_k2 = k2; best_k3 = k3;
                preferred_idx = i;
            }
        }
    } else if (env.phase == PHASE_SHOP) {
        int free_enh_idx = -1, first_enh_idx = -1, best_buy_idx = -1, leave_idx = -1;
        int best_buy_price = 1 << 30, best_buy_type = 1 << 30;
        for (int i = 0; i < pure_act_count; ++i) {
            const ActionC& a = env.pure_actions[i];
            if (a.kind == PK_ENHANCE) {
                if (first_enh_idx < 0) first_enh_idx = i;
                if (a.price == 0 && free_enh_idx < 0) free_enh_idx = i;
            } else if (a.kind == PK_BUY) {
                if (best_buy_idx < 0 || a.price < best_buy_price || (a.price == best_buy_price && a.type < best_buy_type)) {
                    best_buy_idx = i; best_buy_price = a.price; best_buy_type = a.type;
                }
            } else if (a.kind == PK_LEAVE) {
                if (leave_idx < 0) leave_idx = i;
            }
        }
        if (free_enh_idx >= 0) preferred_idx = free_enh_idx;
        else if (best_buy_idx >= 0) preferred_idx = best_buy_idx;
        else if (first_enh_idx >= 0) preferred_idx = first_enh_idx;
        else if (leave_idx >= 0) preferred_idx = leave_idx;
    } else if (env.phase == PHASE_EVENT) {
        double best_u = -1e18;
        for (int i = 0; i < pure_act_count; ++i) {
            const ActionC& a = env.pure_actions[i];
            double u = 0.0;
            if (a.kind == PK_EVENT_OPTION) {
                EventOutcome ocs[4];
                int n_oc = get_event_outcomes(a.index, ocs);
                for (int j = 0; j < n_oc; ++j) {
                    double p = static_cast<double>(ocs[j].n) / static_cast<double>(ocs[j].d);
                    u += p * (static_cast<double>(ocs[j].delta) / 100.0 + (ocs[j].rarity != 0 ? 1.0 : 0.0));
                }
            }
            if (i == 0 || u > best_u) {
                best_u = u;
                preferred_idx = i;
            }
        }
    }

    int rem_cap = env.cap > current_score ? (env.cap - current_score) : 0;
    double rem_minus_half = (static_cast<double>(rem_cap) - 0.5) > 0.0 ? (static_cast<double>(rem_cap) - 0.5) : 0.0;
    double floor_coin_est = 3.1 * static_cast<double>(20 - env.floor) + static_cast<double>(env.coins) / 180.0;
    double common_prior = rem_minus_half < floor_coin_est ? rem_minus_half : floor_coin_est;

    for (int i = 0; i < pure_act_count; ++i) {
        float* row = out_rows + i * PURE_FEATURE_DIM;
        std::memcpy(row, base, PURE_STATE_DIM * sizeof(float));
        std::memset(row + PURE_STATE_DIM, 0, (PURE_FEATURE_DIM - PURE_STATE_DIM) * sizeof(float));

        const ActionC& a = env.pure_actions[i];
        if (a.kind >= 0 && a.kind < 14) row[809 + a.kind] = 1.0f;

        double immediate = 0.0;
        if (a.kind == PK_SELECT && a.index >= 1 && a.index <= oc) {
            const int32_t* card = env.offer[a.index - 1];
            write_card(row + 829, card);
            int target = card[3], old_lv = card[4], new_lv = card[5];
            immediate = static_cast<double>((target < new_lv ? target : new_lv) - (target < old_lv ? target : old_lv));
        }

        row[823] = static_cast<float>(static_cast<double>(a.price) / 740.0);
        row[824] = static_cast<float>(static_cast<double>(env.coins - a.price) / 2000.0);
        row[825] = (a.kind == PK_SELECT || a.kind == PK_BUY) ? static_cast<float>(static_cast<double>(a.index) / 9.0) : 0.0f;
        row[826] = (a.kind == PK_BUY) ? static_cast<float>(static_cast<double>(a.type) / 2.0) : 0.0f;
        row[827] = (a.price == 0) ? 1.0f : 0.0f;
        row[828] = static_cast<float>(immediate / 6.0);

        if (a.kind == PK_EVENT_OPTION || a.kind == PK_SKIP_EVENT) {
            int oid = (a.kind == PK_EVENT_OPTION) ? a.index : 0;
            int o_slot = find_option_index(oid);
            if (o_slot >= 0) row[860 + o_slot] = 1.0f;
            EventOutcome ocs[4];
            int n_oc = get_event_outcomes(oid, ocs);
            double d0 = 0.0, d1 = 0.0, d2 = 0.0;
            double dr[4] = {0.0, 0.0, 0.0, 0.0};
            double ds[3] = {0.0, 0.0, 0.0};
            for (int j = 0; j < n_oc; ++j) {
                double prob = static_cast<double>(ocs[j].n) / static_cast<double>(ocs[j].d);
                double dd = static_cast<double>(ocs[j].delta) / 500.0;
                d0 += prob * dd;
                d1 += prob * std::fabs(dd);
                d2 += prob * dd * dd;
                dr[ocs[j].rarity] += prob;
                if (ocs[j].scope >= 0) ds[ocs[j].scope] += prob;
            }
            row[947] = static_cast<float>(d0);
            row[948] = static_cast<float>(d1);
            row[949] = static_cast<float>(d2);
            for (int j = 0; j < 4; ++j) row[950 + j] = static_cast<float>(dr[j]);
            for (int j = 0; j < 3; ++j) row[954 + j] = static_cast<float>(ds[j]);
        }

        row[957] = static_cast<float>((common_prior + (i == preferred_idx ? 0.25 : 0.0)) / 20.0);
    }
}

void encode_joint_env(
    const SimEnv& env,
    const BatchConfig& cfg,
    float* out_cond_state,
    float* out_cond_actions
) {
    std::memset(out_cond_state, 0, COND_STATE_DIM * sizeof(float));
    if (env.act_count > 0) {
        std::memset(out_cond_actions, 0, static_cast<size_t>(env.act_count) * COND_ACTION_DIM * sizeof(float));
    }

    int pot_budget = cfg.pot_budget;
    int note_budget = cfg.note_budget;
    ConcertoTables tbl = cfg.concerto_view();

    double p_norm = clamp_d(static_cast<double>(pot_budget), 0.0, 5.0) / 5.0;
    double n_norm = clamp_d(static_cast<double>(note_budget), 0.0, 15.0) / 15.0;
    out_cond_state[0] = static_cast<float>(p_norm);
    out_cond_state[1] = static_cast<float>(n_norm);
    out_cond_state[2] = pot_budget > 0 ? 1.0f : 0.0f;
    out_cond_state[3] = note_budget > 0 ? 1.0f : 0.0f;

    int32_t it_role[64], it_target[64], it_actual[64];
    uint8_t it_m6[64];
    int n_items = 0;
    int eff_score_h = 0;

    for (int r = 0; r < env.h_count; ++r) {
        const int32_t* hr = env.h_rows[r];
        int role = hr[0], target = hr[2], actual = hr[3], count = hr[4];
        eff_score_h += (target < actual ? target : actual) * count;
        for (int c = 0; c < count && n_items < 64; ++c) {
            it_role[n_items] = role;
            it_target[n_items] = target;
            it_actual[n_items] = actual;
            it_m6[n_items] = (target == MAX_POT_LV) ? 1 : 0;
            ++n_items;
        }
    }
    for (int pi = 0; pi < 6; ++pi) {
        int role = (pi / 2) + 1;
        for (int k = 0; k < env.pool_len[pi] && n_items < 64; ++k) {
            int t = env.pools[pi][k];
            it_role[n_items] = role;
            it_target[n_items] = t;
            it_actual[n_items] = 0;
            it_m6[n_items] = (t == MAX_POT_LV) ? 1 : 0;
            ++n_items;
        }
    }

    int m6_total = 0, m6_unacq = 0, m6_maxed_raw = 0, m6_unlocked_def = 0, m6_total_def = 0;
    int waste_bb = 0, overflow_bb = 0, sec_bb = 0;
    int role_learned[3] = {0, 0, 0};
    int role_maxed[3] = {0, 0, 0};
    int role_m6_unacq[3] = {0, 0, 0};
    int lead_unmaxed_u = 0;

    for (int i = 0; i < n_items; ++i) {
        int t = it_target[i];
        int a = it_actual[i];
        int r = it_role[i] - 1;
        if (a >= 1) {
            role_learned[r] += 1;
            if (r == 0 && a < MAX_POT_LV) lead_unmaxed_u += 1;
        }
        if (a >= MAX_POT_LV) role_maxed[r] += 1;
        if (it_m6[i]) {
            ++m6_total;
            if (a == 0) { ++m6_unacq; role_m6_unacq[r] += 1; }
            else if (a >= MAX_POT_LV) { ++m6_maxed_raw; }
            else { m6_unlocked_def += (MAX_POT_LV - a); }
            m6_total_def += (MAX_POT_LV - a);
        } else if (t > 0) {
            if (a > t) overflow_bb += (a - t);
            int capped = a < t ? a : t;
            if (capped > 1) sec_bb += (capped - 1);
        } else {
            if (a > 1) waste_bb += (a - 1);
        }
    }
    int total_non_m6_bb = waste_bb + overflow_bb + sec_bb;
    int meta_waste_bb = waste_bb + overflow_bb;

    BrewResult brew_res;
    if (env.brew_cache_valid) {
        brew_res = env.cached_brew;
    } else {
        brew_core(n_items, it_target, it_actual, it_m6, nullptr, pot_budget, 10.0, 1.5, 0.05, 40.0, brew_res);
        env.cached_brew = brew_res;
        env.brew_cache_valid = 1;
    }

    int m6_def_after = 0, m6_unlocked_def_after = 0;
    for (int i = 0; i < n_items; ++i) {
        if (it_m6[i]) {
            int d = MAX_POT_LV - brew_res.mod_levels[i];
            m6_def_after += d;
            if (it_actual[i] >= 1) m6_unlocked_def_after += d;
        }
    }

    int m6_denom = m6_total > 1 ? m6_total : 1;
    out_cond_state[4]  = static_cast<float>(m6_total / 16.0);
    out_cond_state[5]  = static_cast<float>(m6_unacq / 16.0);
    out_cond_state[6]  = (m6_unacq == 0) ? 1.0f : 0.0f;
    out_cond_state[7]  = static_cast<float>(static_cast<double>(m6_maxed_raw) / m6_denom);
    out_cond_state[8]  = static_cast<float>(static_cast<double>(brew_res.must6_maxed_after) / m6_denom);
    out_cond_state[9]  = brew_res.all_must6_before ? 1.0f : 0.0f;
    out_cond_state[10] = brew_res.all_must6_after ? 1.0f : 0.0f;
    out_cond_state[11] = static_cast<float>(m6_unlocked_def / 40.0);
    out_cond_state[12] = static_cast<float>(m6_unlocked_def_after / 40.0);
    out_cond_state[13] = static_cast<float>(m6_total_def / 60.0);
    out_cond_state[14] = static_cast<float>(m6_def_after / 60.0);
    out_cond_state[15] = static_cast<float>((waste_bb < 10 ? waste_bb : 10) / 10.0);
    out_cond_state[16] = static_cast<float>((total_non_m6_bb < 10 ? total_non_m6_bb : 10) / 10.0);
    out_cond_state[17] = (pot_budget > 0)
        ? static_cast<float>((meta_waste_bb < pot_budget ? meta_waste_bb : pot_budget) / 5.0)
        : 0.0f;
    out_cond_state[18] = static_cast<float>(role_learned[0] / 8.0);
    out_cond_state[19] = static_cast<float>(role_learned[1] / 7.0);
    out_cond_state[20] = static_cast<float>(role_learned[2] / 7.0);
    out_cond_state[21] = static_cast<float>(role_m6_unacq[0] / 8.0);
    out_cond_state[22] = static_cast<float>(role_m6_unacq[1] / 7.0);
    out_cond_state[23] = static_cast<float>(role_m6_unacq[2] / 7.0);

    MelodyResult cur_mel;
    if (env.mel_cache_valid && std::memcmp(env.cached_mel_notes, env.notes, sizeof(env.notes)) == 0) {
        cur_mel = env.cached_mel;
    } else {
        melody_core(env.notes, tbl, note_budget, nullptr, 100.0, 10.0, cur_mel);
        std::memcpy(env.cached_mel_notes, env.notes, sizeof(env.notes));
        env.cached_mel = cur_mel;
        env.mel_cache_valid = 1;
    }

    const float* lv1_req = cfg.lv1_req;
    const float* demand_freq = cfg.demand_freq;

    float lv1_def[NUM_NOTES];
    float lv1_surp[NUM_NOTES];
    double total_lv1_def = 0.0, total_lv1_surp = 0.0, total_notes = 0.0;
    double req_sum = 0.0, nonreq_sum = 0.0;
    for (int j = 0; j < NUM_NOTES; ++j) {
        float nj = static_cast<float>(env.notes[j]);
        float df = lv1_req[j] - nj;
        lv1_def[j] = df > 0.0f ? df : 0.0f;
        float sp = nj - lv1_req[j];
        lv1_surp[j] = sp > 0.0f ? sp : 0.0f;
        total_lv1_def += lv1_def[j];
        total_lv1_surp += lv1_surp[j];
        total_notes += nj;
        if (demand_freq[j] > 0.0f) req_sum += nj;
        else nonreq_sum += nj;

        out_cond_state[24 + 0 * 13 + j] = (nj < 99.0f ? nj : 99.0f) / 60.0f;
        out_cond_state[24 + 1 * 13 + j] = lv1_def[j] / 20.0f;
        out_cond_state[24 + 2 * 13 + j] = (lv1_surp[j] < 40.0f ? lv1_surp[j] : 40.0f) / 40.0f;
        out_cond_state[24 + 3 * 13 + j] = demand_freq[j] / 6.0f;
        out_cond_state[24 + 4 * 13 + j] = cfg.drop_mask[j] ? 1.0f : 0.0f;
    }

    int g_cap = tbl.g_count < 6 ? tbl.g_count : 6;
    for (int g = 0; g < g_cap; ++g) {
        int lv_raw = cur_mel.lv_before[g];
        int lv_mod = cur_mel.lv_after[g];
        int t_begin = tbl.group_tier_offsets[g];
        int t_cnt = tbl.group_tier_offsets[g + 1] - t_begin;
        int next_gap = 0;
        if (lv_mod < t_cnt) {
            int t = t_begin + lv_mod;
            for (int r = tbl.tier_req_offsets[t]; r < tbl.tier_req_offsets[t + 1]; ++r) {
                int ni = tbl.req_note_idx[r];
                int cnt = tbl.req_cnt[r];
                if (cnt > cur_mel.mod_notes[ni]) next_gap += (cnt - cur_mel.mod_notes[ni]);
            }
        }
        int capped_gap = next_gap < 45 ? next_gap : 45;
        out_cond_state[89 + g * 3 + 0] = static_cast<float>(lv_raw / 5.0);
        out_cond_state[89 + g * 3 + 1] = static_cast<float>(lv_mod / 5.0);
        out_cond_state[89 + g * 3 + 2] = static_cast<float>(capped_gap / 45.0);
    }

    int g_denom = tbl.g_count > 1 ? tbl.g_count : 1;
    out_cond_state[107] = static_cast<float>(static_cast<double>(cur_mel.lv1_before) / g_denom);
    out_cond_state[108] = static_cast<float>(static_cast<double>(cur_mel.lv1_after) / g_denom);
    out_cond_state[109] = cur_mel.all_lv1_before ? 1.0f : 0.0f;
    out_cond_state[110] = cur_mel.all_lv1_after ? 1.0f : 0.0f;
    out_cond_state[111] = static_cast<float>(cur_mel.sum_lv_before / 30.0);
    out_cond_state[112] = static_cast<float>(cur_mel.sum_lv_after / 30.0);
    out_cond_state[113] = static_cast<float>((total_lv1_def < 60.0 ? total_lv1_def : 60.0) / 60.0);
    out_cond_state[114] = static_cast<float>((total_lv1_surp < 80.0 ? total_lv1_surp : 80.0) / 80.0);
    out_cond_state[115] = static_cast<float>((total_notes < 180.0 ? total_notes : 180.0) / 180.0);

    float* misc = out_cond_state + 116;
    misc[0] = static_cast<float>(env.floor / 20.0);
    misc[1] = static_cast<float>(env.node / 46.0);
    misc[2] = static_cast<float>((20 - env.floor) / 20.0);
    misc[3] = static_cast<float>(env.shopOrdinal / 4.0);
    misc[4] = static_cast<float>(clamp_d(env.coins / 2000.0, -1.0, 4.0));
    misc[5] = static_cast<float>(env.freeEnhance);
    misc[6] = static_cast<float>(env.restocks / 2.0);
    misc[7] = (env.phase == PHASE_PAGE) ? 1.0f : 0.0f;
    misc[8] = (env.phase == PHASE_ENHANCE_PAGE) ? 1.0f : 0.0f;
    misc[9] = (env.phase == PHASE_SHOP) ? 1.0f : 0.0f;
    misc[10] = (env.phase == PHASE_EVENT) ? 1.0f : 0.0f;
    misc[11] = (env.floor >= 19) ? 1.0f : 0.0f;

    int note_goods_cnt = 0, drink_goods_cnt = 0, helpful_cnt = 0, min_helpful_price = 9999;
    float m20 = 0.0f, m21 = 0.0f;
    for (int gi = 0; gi < env.goods_count; ++gi) {
        const ShopGoodC& g = env.goods[gi];
        if (g.purchased) continue;
        if (g.is_note) {
            ++note_goods_cnt;
            int ni = g.note_id - 90011;
            if (ni >= 0 && ni < NUM_NOTES && lv1_def[ni] > 0.0f) {
                ++helpful_cnt;
                if (g.price < min_helpful_price) min_helpful_price = g.price;
                if (env.coins >= g.price) {
                    float q_eff = static_cast<float>(g.quantity) < lv1_def[ni] ? static_cast<float>(g.quantity) : lv1_def[ni];
                    m20 += q_eff / 20.0f;
                    m21 += (g.quantity >= 15 ? 1.0f : 0.0f) / 2.0f;
                }
            }
        } else {
            ++drink_goods_cnt;
        }
    }
    misc[12] = static_cast<float>(note_goods_cnt / 8.0);
    misc[13] = static_cast<float>(drink_goods_cnt / 6.0);
    if (note_goods_cnt > 0) {
        misc[14] = static_cast<float>(helpful_cnt / 6.0);
        misc[15] = (min_helpful_price < 9999) ? static_cast<float>(min_helpful_price / 500.0) : 1.0f;
    }
    misc[16] = (role_learned[0] >= 8) ? 1.0f : 0.0f;
    misc[17] = (role_learned[1] >= 7) ? 1.0f : 0.0f;
    misc[18] = (role_learned[2] >= 7) ? 1.0f : 0.0f;
    misc[19] = (brew_res.all_must6_after && cur_mel.all_lv1_after) ? 1.0f : 0.0f;
    misc[20] = m20;
    misc[21] = m21;
    misc[22] = static_cast<float>((role_maxed[0] + role_maxed[1] + role_maxed[2]) / 20.0);
    double cap_denom = env.cap > 1 ? static_cast<double>(env.cap) : 1.0;
    misc[23] = static_cast<float>(static_cast<double>(env.cap - eff_score_h) / cap_denom);
    misc[24] = static_cast<float>(req_sum / 150.0);
    misc[25] = static_cast<float>(nonreq_sum / 100.0);
    double tot_rn = req_sum + nonreq_sum;
    misc[26] = static_cast<float>(nonreq_sum / (tot_rn > 1.0 ? tot_rn : 1.0));
    misc[27] = (env.coins >= 400) ? 1.0f : 0.0f;
    misc[28] = (env.coins >= 200) ? 1.0f : 0.0f;
    misc[29] = (env.coins >= 100) ? 1.0f : 0.0f;
    misc[30] = (m6_unacq == 0 && m6_unlocked_def <= pot_budget) ? 1.0f : 0.0f;
    misc[31] = cur_mel.all_lv1_after ? 1.0f : 0.0f;

    bool in_shop_or_page = (env.phase == PHASE_SHOP) ||
        ((env.phase == PHASE_PAGE || env.phase == PHASE_ENHANCE_PAGE) && env.has_source && env.src_returnPhase == RET_SHOP);
    int start_idx = env.node - 1;
    if (start_idx < 0) start_idx = 0;
    int future_shops = 0;
    for (int ri = start_idx; ri < ROUTE_LEN; ++ri) {
        if (ROUTE_KIND[ri] == 5) ++future_shops;
    }
    int shops_remaining = 0;
    double battle_coins_before_next_shop = 0.0;
    if (in_shop_or_page) {
        shops_remaining = (1 + future_shops) < 4 ? (1 + future_shops) : 4;
    } else {
        shops_remaining = future_shops < 4 ? future_shops : 4;
        if (future_shops > 0) {
            for (int ri = start_idx; ri < ROUTE_LEN; ++ri) {
                if (ROUTE_KIND[ri] == 5) break;
                if (ROUTE_KIND[ri] == 0) battle_coins_before_next_shop += static_cast<double>(ROUTE_ARG[ri]);
            }
        }
    }

    double shop_enhance_reserve = 0.0, shop_drink_reserve = 0.0;
    if (in_shop_or_page) {
        int pi = env.paidIndex < 0 ? 0 : (env.paidIndex > 3 ? 3 : env.paidIndex);
        for (int k = pi; k < 3; ++k) shop_enhance_reserve += static_cast<double>(PRICES[k]);
        double dr = 0.0;
        for (int j = 0; j < 3; ++j) dr += static_cast<double>(DRINK_PRICES[j]) * static_cast<double>(env.stock[1][j]);
        if (env.stock[0][0] > 0) dr += 100.0;
        shop_drink_reserve = dr < 500.0 ? dr : 500.0;
    } else if (shops_remaining > 0) {
        shop_enhance_reserve = 360.0;
        shop_drink_reserve = 300.0;
    }

    double note_reserve = (!cur_mel.all_lv1_after && shops_remaining > 0) ? 144.0 : 0.0;
    double safe_reserve = shop_enhance_reserve + shop_drink_reserve + note_reserve;
    double projected_shop_coins = static_cast<double>(env.coins) + battle_coins_before_next_shop;

    float page_is_ordinary_pool = (env.phase == PHASE_PAGE && (!env.has_source || env.src_roleMode == MODE_ANY)) ? 1.0f : 0.0f;
    float page_is_targeted_pool = (env.phase == PHASE_PAGE && env.has_source && (env.src_roleMode == MODE_MAIN || env.src_roleMode == MODE_BOUND)) ? 1.0f : 0.0f;
    float page_is_rare_pool = (env.phase == PHASE_PAGE && env.has_source && env.src_rarity == RARITY_RARE) ? 1.0f : 0.0f;

    out_cond_state[148] = in_shop_or_page ? 1.0f : 0.0f;
    out_cond_state[149] = static_cast<float>(shops_remaining / 4.0);
    out_cond_state[150] = (env.floor >= 13 && shops_remaining > 0) ? 1.0f : 0.0f;
    out_cond_state[151] = static_cast<float>(battle_coins_before_next_shop / 1000.0);
    out_cond_state[152] = static_cast<float>(clamp_d(projected_shop_coins / 2000.0, -1.0, 4.0));
    out_cond_state[153] = static_cast<float>(shop_enhance_reserve / 500.0);
    out_cond_state[154] = static_cast<float>(shop_drink_reserve / 500.0);
    out_cond_state[155] = static_cast<float>(safe_reserve / 1000.0);
    out_cond_state[156] = static_cast<float>(clamp_d((projected_shop_coins - safe_reserve) / 1000.0, -1.0, 2.0));
    out_cond_state[157] = page_is_ordinary_pool;
    out_cond_state[158] = page_is_targeted_pool;
    out_cond_state[159] = page_is_rare_pool;

    // [160:172] v4 explicit mechanism features (zero-leakage, public state only)
    const int rl0 = role_learned[0];
    const int rl1 = role_learned[1];
    const int rl2 = role_learned[2];
    const int m6u0 = role_m6_unacq[0];
    const bool c1_weight_collapse = (rl0 >= 6) && (m6u0 > 0) && ((rl1 < rl2 ? rl1 : rl2) <= 4);

    int spec_drinks_on_shelf = 0;
    int ord_drinks_on_shelf = 0;
    if (env.phase == PHASE_SHOP) {
        for (int gi = 0; gi < env.goods_count; ++gi) {
            const ShopGoodC& g = env.goods[gi];
            if (g.purchased || g.is_note) continue;
            if (g.role == 2) ++spec_drinks_on_shelf;
            else if (g.role == 1) ++ord_drinks_on_shelf;
        }
    }

    bool page_has_lv0_must6 = false;
    bool page_has_rare_lv0_must6 = false;
    if (env.phase == PHASE_PAGE && env.offer_count > 0) {
        for (int oi = 0; oi < env.offer_count; ++oi) {
            if (env.offer[oi][0] == 1 && env.offer[oi][4] == 0 && env.offer[oi][3] == MAX_POT_LV) {
                page_has_lv0_must6 = true;
                if (env.offer[oi][2] == 1) {
                    page_has_rare_lv0_must6 = true;
                }
            }
        }
    }

    float restock_risk = 0.0f;
    if (env.shopOrdinal < 4 && m6u0 > 0) {
        if (env.restocks == 0) restock_risk = 1.0f;
        else if (env.restocks == 1) restock_risk = 0.5f;
    }
    const double lead_slots_raw = static_cast<double>(rl0) / 6.0;
    const double lead_slots_norm = lead_slots_raw < 1.5 ? lead_slots_raw : 1.5;
    const int spec_cap = spec_drinks_on_shelf < 3 ? spec_drinks_on_shelf : 3;
    const int ord_cap = ord_drinks_on_shelf < 4 ? ord_drinks_on_shelf : 4;

    out_cond_state[160] = c1_weight_collapse ? 1.0f : 0.0f;
    out_cond_state[161] = (rl0 >= 6) ? static_cast<float>(static_cast<double>(m6u0) / 4.0) : 0.0f;
    out_cond_state[162] = static_cast<float>(lead_slots_norm);
    out_cond_state[163] = static_cast<float>(static_cast<double>(env.restocks) / 2.0);
    out_cond_state[164] = restock_risk;
    out_cond_state[165] = (env.shopOrdinal == 4 && env.phase == PHASE_SHOP && spec_drinks_on_shelf == 0 && m6u0 > 0) ? 1.0f : 0.0f;
    out_cond_state[166] = static_cast<float>(static_cast<double>(spec_cap) / 3.0);
    out_cond_state[167] = static_cast<float>(static_cast<double>(ord_cap) / 4.0);
    out_cond_state[168] = page_has_lv0_must6 ? 1.0f : 0.0f;
    out_cond_state[169] = page_has_rare_lv0_must6 ? 1.0f : 0.0f;
    out_cond_state[170] = (env.shopOrdinal == 4 && env.restocks == 0 && env.coins <= 500) ? 1.0f : 0.0f;
    out_cond_state[171] = static_cast<float>(static_cast<double>(lead_unmaxed_u) / 6.0);

    const bool src_targets_lead = (env.has_source != 0) && (env.src_roleMode == MODE_MAIN || env.src_boundRole == 1);

    bool offer_has_useful = false;
    if (env.offer_count > 0) {
        bool need_bb = (pot_budget > 0 && m6_unlocked_def > meta_waste_bb);
        for (int oi = 0; oi < env.offer_count; ++oi) {
            int target = env.offer[oi][3];
            int old_lv = env.offer[oi][4];
            int new_lv = env.offer[oi][5];
            if (target == MAX_POT_LV && old_lv < MAX_POT_LV) { offer_has_useful = true; break; }
            int eff_gain = (target < new_lv ? target : new_lv) - (target < old_lv ? target : old_lv);
            if (target > 0 && target < MAX_POT_LV && eff_gain > 0 && (target >= 4 || eff_gain >= 2)) {
                offer_has_useful = true; break;
            }
            if (need_bb) {
                bool is_waste = (target == 0);
                int old_bb = is_waste ? (old_lv > 1 ? old_lv - 1 : 0) : (old_lv > target ? old_lv - target : 0);
                int new_bb = is_waste ? (new_lv > 1 ? new_lv - 1 : 0) : (new_lv > target ? new_lv - target : 0);
                if (new_bb > old_bb) { offer_has_useful = true; break; }
            }
        }
    }

    int rem_pool_role[3];
    for (int r = 0; r < 3; ++r) {
        rem_pool_role[r] = env.pool_len[2 * r] + env.pool_len[2 * r + 1];
    }

    int32_t n_after[NUM_NOTES];
    MelodyResult mel_after;

    for (int i = 0; i < env.act_count; ++i) {
        float* row = out_cond_actions + i * COND_ACTION_DIM;
        const ActionC& a = env.actions[i];

        if (a.kind >= 0 && a.kind < 9) row[a.kind] = 1.0f;
        row[9]  = (env.joint_to_pure[i] >= 0) ? 1.0f : 0.0f;
        row[10] = static_cast<float>(a.price / 500.0);
        row[11] = static_cast<float>((env.coins - a.price) / 2000.0);
        row[12] = (a.price == 0) ? 1.0f : 0.0f;
        row[13] = static_cast<float>(p_norm);
        row[14] = static_cast<float>(n_norm);

        if (a.kind == JK_SELECT && a.index >= 1 && a.index <= env.offer_count) {
            const int32_t* c = env.offer[a.index - 1];
            int is_new = c[0], role = c[1], quality = c[2], target = c[3], old_lv = c[4], new_lv = c[5];
            int gain_lv = new_lv - old_lv;
            bool is_m6 = (target == MAX_POT_LV);
            bool is_sec = (target > 0 && target < MAX_POT_LV);
            bool is_waste = (target == 0);

            row[15] = static_cast<float>(is_new);
            row[16] = is_m6 ? 1.0f : 0.0f;
            row[17] = is_sec ? 1.0f : 0.0f;
            row[18] = is_waste ? 1.0f : 0.0f;
            row[19] = (is_m6 && old_lv == 0) ? 1.0f : 0.0f;
            row[20] = (is_m6 && new_lv >= MAX_POT_LV) ? 1.0f : 0.0f;
            int eff_gain = (target < new_lv ? target : new_lv) - (target < old_lv ? target : old_lv);
            row[21] = static_cast<float>(eff_gain / 6.0);
            row[22] = static_cast<float>(gain_lv / 6.0);
            row[23] = static_cast<float>(old_lv / 6.0);
            row[24] = static_cast<float>(new_lv / 6.0);
            int old_bb = is_waste ? (old_lv > 1 ? old_lv - 1 : 0) : (old_lv > target ? old_lv - target : 0);
            int new_bb = is_waste ? (new_lv > 1 ? new_lv - 1 : 0) : (new_lv > target ? new_lv - target : 0);
            int bb_gain = new_bb > old_bb ? (new_bb - old_bb) : 0;
            row[25] = static_cast<float>(bb_gain / 5.0);
            row[26] = static_cast<float>((bb_gain / 5.0) * p_norm * (m6_unlocked_def > meta_waste_bb ? 1.0 : 0.0));
            row[27] = (role == 1) ? 1.0f : 0.0f;
            row[28] = (role == 2) ? 1.0f : 0.0f;
            row[29] = (role == 3) ? 1.0f : 0.0f;
            row[30] = (quality == 1) ? 1.0f : 0.0f;
            int cap_slots = (role == 1) ? 8 : 7;
            int cur_slots = role_learned[role - 1];
            row[31] = (is_new && (cur_slots + 1 == cap_slots)) ? 1.0f : 0.0f;
            row[32] = (is_new && (cur_slots >= cap_slots)) ? 1.0f : 0.0f;
            row[33] = (!is_m6 && brew_res.all_must6_after) ? 1.0f : 0.0f;
            row[34] = (is_m6 && !brew_res.all_must6_after) ? 1.0f : 0.0f;

            int m6_unacq_r = role_m6_unacq[role - 1];
            int rem_pool_r = rem_pool_role[role - 1];
            row[76] = static_cast<float>(
                static_cast<double>(
                    (cap_slots - (cur_slots + (is_new ? 1 : 0)))
                    - (m6_unacq_r - ((is_m6 && old_lv == 0) ? 1 : 0))
                ) / 8.0
            );
            row[77] = (is_new && !is_m6 && (cap_slots - (cur_slots + 1)) < m6_unacq_r) ? 1.0f : 0.0f;
            row[78] = (is_new && !is_m6 && m6_unacq_r > 0 && (cap_slots - (cur_slots + 1)) == m6_unacq_r) ? 1.0f : 0.0f;
            row[79] = static_cast<float>(static_cast<double>(m6_unacq_r) / (rem_pool_r > 1 ? static_cast<double>(rem_pool_r) : 1.0));
        } else if (a.kind == JK_BUY_NOTE) {
            int target_sid = a.index - 1;
            int found_gi = -1;
            for (int gi = 0; gi < env.goods_count; ++gi) {
                if (!env.goods[gi].purchased && env.goods[gi].sid == target_sid) {
                    found_gi = gi;
                    break;
                }
            }
            if (found_gi >= 0) {
                const ShopGoodC& g = env.goods[found_gi];
                int ni = g.note_id - 90011;
                if (ni >= 0 && ni < NUM_NOTES) {
                    for (int j = 0; j < NUM_NOTES; ++j) n_after[j] = env.notes[j];
                    n_after[ni] += g.quantity;
                    melody_core(n_after, tbl, note_budget, nullptr, 100.0, 10.0, mel_after);

                    int d_lv1_raw = mel_after.lv1_before - cur_mel.lv1_before;
                    int d_lv1_mod = mel_after.lv1_after - cur_mel.lv1_after;
                    int d_sum_raw = mel_after.sum_lv_before - cur_mel.sum_lv_before;
                    int d_sum_mod = mel_after.sum_lv_after - cur_mel.sum_lv_after;
                    int d_moved = cur_mel.notes_moved - mel_after.notes_moved;
                    double def_before = static_cast<double>(lv1_def[ni]);
                    double def_reduced = def_before < static_cast<double>(g.quantity) ? def_before : static_cast<double>(g.quantity);
                    double gp_denom = g.price > 50 ? static_cast<double>(g.price) : 50.0;
                    double bp_denom = g.base_price > 1 ? static_cast<double>(g.base_price) : 1.0;

                    row[35] = static_cast<float>(g.quantity / 15.0);
                    row[36] = (g.price < g.base_price) ? 1.0f : 0.0f;
                    row[37] = static_cast<float>((g.base_price - g.price) / bp_denom);
                    row[38] = static_cast<float>(demand_freq[ni] / 6.0);
                    row[39] = static_cast<float>(def_before / 20.0);
                    row[40] = static_cast<float>(def_reduced / 15.0);
                    row[41] = static_cast<float>(d_lv1_raw / 3.0);
                    row[42] = static_cast<float>(d_lv1_mod / 3.0);
                    row[43] = (mel_after.all_lv1_after && !cur_mel.all_lv1_after) ? 1.0f : 0.0f;
                    row[44] = static_cast<float>(d_sum_raw / 4.0);
                    row[45] = static_cast<float>(d_sum_mod / 4.0);
                    row[46] = static_cast<float>(d_moved / 15.0);
                    row[47] = cur_mel.all_lv1_after ? 1.0f : 0.0f;
                    row[48] = (g.note_id == 90016 || g.note_id == 90022 || g.note_id == 90012) ? 1.0f : 0.0f;
                    row[49] = static_cast<float>(env.notes[ni] / 60.0);
                    row[50] = static_cast<float>((d_lv1_mod * 100.0) / gp_denom);
                    row[51] = static_cast<float>((d_sum_mod * 100.0) / gp_denom);
                    row[52] = static_cast<float>((def_reduced * 10.0) / gp_denom);
                }
            }
        } else if (a.kind == JK_EVENT_OPTION) {
            int opt = a.index;
            bool is_spec = (opt >= 10701 && opt <= 10707) || (opt >= 10801 && opt <= 10807);
            bool is_rand = (opt == 10708 || opt == 10808 || opt == 11403 || opt == 12001 || opt == 12002 || opt == 12702);
            row[55] = (opt == 10502) ? 1.0f : 0.0f;
            row[56] = (opt == 10301) ? 1.0f : 0.0f;
            row[57] = (opt == 10401) ? 1.0f : 0.0f;
            row[58] = is_spec ? 1.0f : 0.0f;
            row[59] = is_rand ? 1.0f : 0.0f;
            if (is_spec) {
                int ni = (90010 + (opt % 100)) - 90011;
                int qty = (opt < 10800) ? 5 : 10;
                for (int j = 0; j < NUM_NOTES; ++j) n_after[j] = env.notes[j];
                n_after[ni] += qty;
                melody_core(n_after, tbl, note_budget, nullptr, 100.0, 10.0, mel_after);
                row[60] = static_cast<float>((mel_after.lv1_after - cur_mel.lv1_after) / 3.0);
                row[61] = static_cast<float>((mel_after.sum_lv_after - cur_mel.sum_lv_after) / 4.0);
                double def_red = static_cast<double>(lv1_def[ni]) < static_cast<double>(qty)
                    ? static_cast<double>(lv1_def[ni]) : static_cast<double>(qty);
                row[62] = static_cast<float>(def_red / 10.0);
            }
            if (opt == 10301 || opt == 10401) {
                double pay_n = (opt == 10301) ? 5.0 : 10.0;
                row[63] = (total_lv1_surp >= pay_n + 5.0) ? 1.0f : 0.0f;
                row[64] = static_cast<float>(clamp_d((total_lv1_surp - pay_n) / 30.0, -1.0, 2.0));
            }
        } else if (a.kind == JK_BUY) {
            row[65] = (a.type == 2) ? 1.0f : 0.0f;
            row[66] = (a.type == 1) ? 1.0f : 0.0f;
            row[67] = (m6_unacq > 0) ? 1.0f : 0.0f;
        } else if (a.kind == JK_ENHANCE) {
            row[65] = (m6_unlocked_def > pot_budget) ? 1.0f : 0.0f;
            row[66] = static_cast<float>(env.freeEnhance);
        } else if (a.kind == JK_RESTOCK) {
            row[65] = (!cur_mel.all_lv1_after) ? 1.0f : 0.0f;
            row[66] = (!brew_res.all_must6_after) ? 1.0f : 0.0f;
            row[67] = (env.floor >= 19) ? 1.0f : 0.0f;
        }

        double coins_after_proj = projected_shop_coins - static_cast<double>(a.price);
        bool breaches_safe = (a.price > 0 && shops_remaining > 0 && coins_after_proj < safe_reserve);
        row[68] = static_cast<float>(clamp_d((coins_after_proj - safe_reserve) / 1000.0, -1.0, 2.0));
        row[69] = breaches_safe ? 1.0f : 0.0f;
        row[70] = (breaches_safe && env.floor >= 13) ? 1.0f : 0.0f;
        if (a.kind == JK_REROLL) {
            row[71] = (page_is_ordinary_pool > 0.5f) ? 1.0f : 0.0f;
            row[72] = (page_is_targeted_pool > 0.5f) ? 1.0f : 0.0f;
            row[73] = (env.floor >= 12) ? static_cast<float>((env.floor - 11) / 9.0) : 0.0f;
            row[74] = (shops_remaining > 0)
                ? static_cast<float>(clamp_d((safe_reserve - coins_after_proj) / (safe_reserve > 100.0 ? safe_reserve : 100.0), 0.0, 1.5))
                : 0.0f;
            row[75] = offer_has_useful ? 1.0f : 0.0f;
        }

        // [80:88] v4 explicit mechanism action features
        bool is_lv0_m6 = false;
        bool is_rare_lv0_m6 = false;
        if (env.phase == PHASE_PAGE && a.kind == JK_SELECT && a.index >= 1 && a.index <= env.offer_count) {
            const int32_t* c = env.offer[a.index - 1];
            if (c[0] == 1 && c[4] == 0 && c[3] == MAX_POT_LV) {
                is_lv0_m6 = true;
                if (c[2] == 1) is_rare_lv0_m6 = true;
            }
            if (c[0] == 1 && c[1] == 1 && c[3] < MAX_POT_LV && rl0 >= 5 && m6u0 > 0) {
                row[86] = 1.0f;
            }
        }
        if (is_lv0_m6) {
            row[80] = 1.0f;
            if (is_rare_lv0_m6) row[81] = 1.0f;
        } else if (page_has_lv0_must6) {
            row[82] = 1.0f;
        }
        if (a.kind == JK_RESTOCK && env.shopOrdinal < 4 && env.restocks == 1 && m6u0 > 0) {
            row[83] = 1.0f;
        } else if (a.kind == JK_BUY) {
            if (a.type == 2 && rl0 >= 6 && m6u0 > 0) row[84] = 1.0f;
            else if (a.type == 1 && c1_weight_collapse && spec_drinks_on_shelf > 0) row[85] = 1.0f;
        } else if (a.kind == JK_REROLL && env.phase == PHASE_PAGE && src_targets_lead && m6u0 > 0 && !page_has_lv0_must6) {
            row[87] = 1.0f;
        }
    }
}

// ============================================================================
// 10. Exact Terminal Evaluation (exact port of objectives.py:evaluate_terminal_state)
// ============================================================================

void eval_terminal_env(const SimEnv& env, const BatchConfig& cfg, TerminalEvalC& out) {
    int32_t it_target[64], it_actual[64];
    uint8_t it_m6[64];
    int n_items = 0;
    int pot_actual_sum = 0;

    for (int r = 0; r < env.h_count; ++r) {
        const int32_t* hr = env.h_rows[r];
        int target = hr[2], actual = hr[3], count = hr[4];
        pot_actual_sum += actual * count;
        for (int c = 0; c < count && n_items < 64; ++c) {
            it_target[n_items] = target;
            it_actual[n_items] = actual;
            it_m6[n_items] = (target == MAX_POT_LV) ? 1 : 0;
            ++n_items;
        }
    }
    for (int pi = 0; pi < 6; ++pi) {
        for (int k = 0; k < env.pool_len[pi] && n_items < 64; ++k) {
            int t = env.pools[pi][k];
            it_target[n_items] = t;
            it_actual[n_items] = 0;
            it_m6[n_items] = (t == MAX_POT_LV) ? 1 : 0;
            ++n_items;
        }
    }

    ConcertoTables tbl = cfg.concerto_view();
    int32_t raw_lvs[16];
    eval_concerto_levels(env.notes, tbl, raw_lvs);
    int raw_conc_score = 0;
    if (tbl.tier_scores != nullptr) {
        for (int g = 0; g < tbl.g_count; ++g) {
            if (raw_lvs[g] > 0) {
                int t_idx = tbl.group_tier_offsets[g] + (raw_lvs[g] - 1);
                raw_conc_score += tbl.tier_scores[t_idx];
            }
        }
    }
    int raw_note_score = 0;
    for (int j = 0; j < NUM_NOTES; ++j) {
        raw_note_score += 15 * (env.notes[j] < 99 ? env.notes[j] : 99);
    }
    int build_score = 6 * 180 + 60 * pot_actual_sum + raw_note_score + raw_conc_score;

    const ObjectiveConfigC& oc = cfg.obj_cfg;
    bool gate_ok = (!oc.enforce_score_gate) || (build_score >= 5800);
    int eff_pot_budget = gate_ok ? cfg.pot_budget : 0;
    int eff_note_budget = gate_ok ? cfg.note_budget : 0;

    BrewResult pot_res;
    brew_core(
        n_items, it_target, it_actual, it_m6, nullptr, eff_pot_budget,
        oc.w_must6_level, oc.w_secondary_level, oc.w_extra_potential, oc.bonus_all_must6,
        pot_res
    );

    const double* g_w = oc.has_group_extra_weights ? oc.group_extra_weights : nullptr;
    MelodyResult note_res;
    melody_core(
        env.notes, tbl, eff_note_budget, g_w,
        oc.w_concerto_lv1 * 10.0, oc.w_concerto_extra_level * 10.0,
        note_res
    );

    int raw_pot_eff = 0, mod_pot_eff = 0;
    for (int i = 0; i < n_items; ++i) {
        raw_pot_eff += (it_target[i] < it_actual[i] ? it_target[i] : it_actual[i]);
        mod_pot_eff += (it_target[i] < pot_res.mod_levels[i] ? it_target[i] : pot_res.mod_levels[i]);
    }

    bool raw_grad = pot_res.all_must6_before && note_res.all_lv1_before;
    bool mod_grad = pot_res.all_must6_after && note_res.all_lv1_after;

    double reward = 0.0;
    for (int i = 0; i < n_items; ++i) {
        int lv = pot_res.mod_levels[i];
        int tgt = it_target[i];
        if (it_m6[i]) {
            reward += oc.w_must6_level * static_cast<double>(lv < MAX_POT_LV ? lv : MAX_POT_LV);
            if (lv == 0) reward -= oc.penalty_must6_unacquired;
        } else if (tgt > 0) {
            reward += oc.w_secondary_level * static_cast<double>(lv < tgt ? lv : tgt);
            if (lv > tgt) reward += oc.w_extra_potential * static_cast<double>(lv - tgt);
        } else {
            reward += oc.w_extra_potential * static_cast<double>(lv);
        }
    }
    if (pot_res.all_must6_after) reward += oc.bonus_all_must6;

    reward += oc.w_concerto_lv1 * static_cast<double>(note_res.lv1_after);
    if (note_res.all_lv1_after) reward += oc.bonus_all_concerto_lv1;
    for (int g = 0; g < tbl.g_count; ++g) {
        if (note_res.lv_after[g] > 1) {
            double gw = g_w ? g_w[g] : 1.0;
            reward += oc.w_concerto_extra_level * gw * static_cast<double>(note_res.lv_after[g] - 1);
        }
    }
    if (mod_grad) reward += oc.bonus_graduated;

    int capped_notes[NUM_NOTES];
    int sum_capped = 0;
    for (int j = 0; j < NUM_NOTES; ++j) {
        capped_notes[j] = note_res.mod_notes[j] < 99 ? note_res.mod_notes[j] : 99;
        sum_capped += capped_notes[j];
    }
    reward += oc.w_note_total * static_cast<double>(sum_capped);
    for (int k = 0; k < oc.n_preferred_notes; ++k) {
        int ni = oc.preferred_note_indices[k];
        if (ni >= 0 && ni < NUM_NOTES) {
            reward += oc.w_preferred_note * static_cast<double>(capped_notes[ni]);
        }
    }

    if (oc.w_smooth_must6_progress > 0.0) {
        int m6_total = pot_res.must6_total;
        int def_after = 0;
        for (int i = 0; i < n_items; ++i) {
            if (it_m6[i]) {
                int lv = pot_res.mod_levels[i] < MAX_POT_LV ? pot_res.mod_levels[i] : MAX_POT_LV;
                def_after += (MAX_POT_LV - lv);
            }
        }
        int denom = (MAX_POT_LV * m6_total) > 1 ? (MAX_POT_LV * m6_total) : 1;
        double prog = 1.0 - static_cast<double>(def_after) / static_cast<double>(denom);
        reward += oc.w_smooth_must6_progress * (prog * prog);
    }
    if (oc.w_smooth_unlock_ratio > 0.0) {
        int denom = pot_res.must6_total > 1 ? pot_res.must6_total : 1;
        reward += oc.w_smooth_unlock_ratio * (static_cast<double>(pot_res.must6_unlocked) / static_cast<double>(denom));
    }
    if (oc.bonus_all_must6_unlocked > 0.0 && pot_res.must6_total > 0 && pot_res.must6_unlocked == pot_res.must6_total) {
        reward += oc.bonus_all_must6_unlocked;
    }

    out.tiered_reward = reward;
    out.mod_graduated = mod_grad ? 1 : 0;
    out.mod_all_must6 = pot_res.all_must6_after ? 1 : 0;
    out.mod_all_concerto_lv1 = note_res.all_lv1_after ? 1 : 0;
    out.raw_graduated = raw_grad ? 1 : 0;
    out.raw_all_must6 = pot_res.all_must6_before ? 1 : 0;
    out.raw_all_concerto_lv1 = note_res.all_lv1_before ? 1 : 0;
    out.mod_must6_maxed = pot_res.must6_maxed_after;
    out.mod_must6_unlocked = pot_res.must6_unlocked;
    out.must6_total = pot_res.must6_total;
    out.mod_concerto_lv1_count = note_res.lv1_after;
    out.mod_concerto_level_sum = note_res.sum_lv_after;
    out.raw_concerto_lv1_count = note_res.lv1_before;
    out.raw_concerto_level_sum = note_res.sum_lv_before;
    out.mod_potential_effective = mod_pot_eff;
    out.raw_potential_effective = raw_pot_eff;
    out.build_score_estimate = build_score;
    out.pot_points_moved = pot_res.points_moved;
    out.note_points_moved = note_res.notes_moved;
}

// ============================================================================
// 11. Config Builder & Snapshot Copy Helpers
// ============================================================================

std::shared_ptr<BatchConfig> build_config(
    int32_t n_D, const int32_t* pool_D,
    int32_t n_C, const int32_t* pool_C,
    int32_t n_N, const int32_t* pool_N,
    int32_t g_count,
    const int32_t* group_tier_offsets,
    const int32_t* tier_req_offsets,
    const int32_t* req_note_idx,
    const int32_t* req_cnt,
    const int32_t* tier_scores,
    const ObjectiveConfigC* obj_cfg,
    int32_t pot_budget,
    int32_t note_budget
) {
    auto cfg = std::make_shared<BatchConfig>();
    std::memset(cfg->drop_mask, 0, sizeof(cfg->drop_mask));
    cfg->n_D = n_D > NUM_NOTES ? NUM_NOTES : n_D;
    for (int i = 0; i < cfg->n_D; ++i) {
        int c = pool_D[i];
        cfg->pool_D[i] = c;
        cfg->drop_nids[i] = 90011 + c;
        if (c >= 0 && c < NUM_NOTES) cfg->drop_mask[c] = 1;
    }
    cfg->n_C = n_C > NUM_NOTES ? NUM_NOTES : n_C;
    for (int i = 0; i < cfg->n_C; ++i) cfg->pool_C[i] = pool_C[i];
    cfg->n_N = n_N > NUM_NOTES ? NUM_NOTES : n_N;
    for (int i = 0; i < cfg->n_N; ++i) cfg->pool_N[i] = pool_N[i];

    cfg->g_count = g_count > 16 ? 16 : (g_count < 0 ? 0 : g_count);
    cfg->group_tier_offsets.assign(group_tier_offsets, group_tier_offsets + cfg->g_count + 1);
    int n_tiers = cfg->group_tier_offsets.back();
    cfg->tier_req_offsets.assign(tier_req_offsets, tier_req_offsets + n_tiers + 1);
    int n_reqs = cfg->tier_req_offsets.back();
    if (n_reqs > 0) {
        cfg->req_note_idx.assign(req_note_idx, req_note_idx + n_reqs);
        cfg->req_cnt.assign(req_cnt, req_cnt + n_reqs);
    }
    if (tier_scores != nullptr && n_tiers > 0) {
        cfg->tier_scores.assign(tier_scores, tier_scores + n_tiers);
    }

    if (obj_cfg != nullptr) {
        cfg->obj_cfg = *obj_cfg;
    } else {
        std::memset(&cfg->obj_cfg, 0, sizeof(ObjectiveConfigC));
        cfg->obj_cfg.w_must6_level = 2.0;
        cfg->obj_cfg.penalty_must6_unacquired = 4.0;
        cfg->obj_cfg.bonus_all_must6 = 16.0;
        cfg->obj_cfg.w_concerto_lv1 = 4.5;
        cfg->obj_cfg.bonus_all_concerto_lv1 = 12.0;
        cfg->obj_cfg.bonus_graduated = 20.0;
        cfg->obj_cfg.w_secondary_level = 0.8;
        cfg->obj_cfg.w_concerto_extra_level = 0.7;
        cfg->obj_cfg.w_extra_potential = 0.04;
        cfg->obj_cfg.w_note_total = 0.01;
    }
    cfg->pot_budget = pot_budget;
    cfg->note_budget = note_budget;
    cfg->strict_live_events = 1;
    cfg->allow_buy_note = 1;

    std::memset(cfg->lv1_req, 0, sizeof(cfg->lv1_req));
    std::memset(cfg->demand_freq, 0, sizeof(cfg->demand_freq));
    for (int g = 0; g < cfg->g_count; ++g) {
        int t_begin = cfg->group_tier_offsets[g];
        int t_end = cfg->group_tier_offsets[g + 1];
        if (t_begin >= t_end) continue;
        for (int r = cfg->tier_req_offsets[t_begin]; r < cfg->tier_req_offsets[t_begin + 1]; ++r) {
            int ni = cfg->req_note_idx[r];
            float cnt = static_cast<float>(cfg->req_cnt[r]);
            if (cnt > cfg->lv1_req[ni]) cfg->lv1_req[ni] = cnt;
            cfg->demand_freq[ni] += 1.0f;
        }
    }
    return cfg;
}

void copy_public_snapshot_to_env(const PublicSnapshotC& snap, SimEnv& env) {
    env.phase = snap.phase;
    env.node = snap.node;
    env.floor = snap.floor;
    env.shopOrdinal = snap.shopOrdinal;
    env.shopReturnPhase = snap.shopReturnPhase;
    env.coins = snap.coins;
    env.freeEnhance = static_cast<uint8_t>(snap.freeEnhance ? 1 : 0);
    env.paidIndex = snap.paidIndex;
    env.restocks = snap.restocks;
    env.firstInitial = static_cast<uint8_t>(snap.firstInitial ? 1 : 0);
    env.P = static_cast<uint8_t>(snap.P ? 1 : 0);
    env.Q = static_cast<uint8_t>(snap.Q ? 1 : 0);
    env.h = snap.h;
    env.cap = snap.cap;
    env.k = snap.k;
    env.eventId = snap.eventId;
    env.has_source = static_cast<uint8_t>(snap.has_source ? 1 : 0);
    env.src_rarity = snap.src_rarity;
    env.src_roleMode = snap.src_roleMode;
    env.src_boundRole = snap.src_boundRole;
    env.src_returnPhase = snap.src_returnPhase;
    env.src_rerollAllowed = static_cast<uint8_t>(snap.src_rerollAllowed ? 1 : 0);

    env.h_count = snap.h_count < MAX_H_ROWS ? snap.h_count : MAX_H_ROWS;
    for (int i = 0; i < env.h_count; ++i) {
        for (int j = 0; j < 5; ++j) env.h_rows[i][j] = snap.h_rows[i * 5 + j];
    }
    for (int pi = 0; pi < 6; ++pi) {
        env.pool_len[pi] = snap.pool_lens[pi];
        for (int j = 0; j < 9; ++j) env.pools[pi][j] = snap.pools[pi * 9 + j];
    }
    env.stock[0][0] = snap.stock[0];
    env.stock[0][1] = snap.stock[1];
    env.stock[0][2] = snap.stock[2];
    env.stock[1][0] = snap.stock[3];
    env.stock[1][1] = snap.stock[4];
    env.stock[1][2] = snap.stock[5];

    env.offer_count = snap.offer_count < MAX_OFFERS ? snap.offer_count : MAX_OFFERS;
    for (int i = 0; i < env.offer_count; ++i) {
        for (int j = 0; j < 7; ++j) env.offer[i][j] = snap.offer_rows[i * 7 + j];
    }
    env.seen_mask = snap.seen_mask;
    env.ev_opt_count = snap.ev_opt_count < MAX_EV_OPTS ? snap.ev_opt_count : MAX_EV_OPTS;
    for (int i = 0; i < env.ev_opt_count; ++i) env.ev_options[i] = snap.ev_options[i];

    for (int i = 0; i < BELIEF_DIM; ++i) {
        env.eBel[i] = snap.eBel[i];
        env.cBel[i] = snap.cBel[i];
    }
    for (int i = 0; i < NUM_NOTES; ++i) env.notes[i] = snap.notes[i];

    env.goods_count = snap.goods_count < MAX_GOODS ? snap.goods_count : MAX_GOODS;
    for (int i = 0; i < env.goods_count; ++i) {
        const int32_t* gr = snap.goods_rows + i * 10;
        env.goods[i] = {gr[0], gr[1], gr[2], gr[3], gr[4], gr[5], gr[6], gr[7], gr[8], gr[9]};
    }
    env.shelf_generation = snap.shelf_generation;
    env.shelf_cause = snap.shelf_cause;
    env.ev_disabled_count = snap.ev_disabled_count < MAX_EV_OPTS ? snap.ev_disabled_count : MAX_EV_OPTS;
    for (int i = 0; i < env.ev_disabled_count; ++i) env.ev_disabled[i] = snap.ev_disabled[i];
    env.event_option_cnt = snap.event_option_cnt;
    env.steps = snap.steps;
}

void copy_env_to_public_snapshot(const SimEnv& env, PublicSnapshotC& snap) {
    std::memset(&snap, 0, sizeof(PublicSnapshotC));
    snap.phase = env.phase;
    snap.node = env.node;
    snap.floor = env.floor;
    snap.shopOrdinal = env.shopOrdinal;
    snap.shopReturnPhase = env.shopReturnPhase;
    snap.coins = env.coins;
    snap.freeEnhance = env.freeEnhance;
    snap.paidIndex = env.paidIndex;
    snap.restocks = env.restocks;
    snap.firstInitial = env.firstInitial;
    snap.P = env.P;
    snap.Q = env.Q;
    snap.h = env.h;
    snap.cap = env.cap;
    snap.k = env.k;
    snap.eventId = env.eventId;
    snap.has_source = env.has_source;
    snap.src_rarity = env.src_rarity;
    snap.src_roleMode = env.src_roleMode;
    snap.src_boundRole = env.src_boundRole;
    snap.src_returnPhase = env.src_returnPhase;
    snap.src_rerollAllowed = env.src_rerollAllowed;

    snap.h_count = env.h_count;
    for (int i = 0; i < env.h_count; ++i) {
        for (int j = 0; j < 5; ++j) snap.h_rows[i * 5 + j] = env.h_rows[i][j];
    }
    for (int pi = 0; pi < 6; ++pi) {
        snap.pool_lens[pi] = env.pool_len[pi];
        for (int j = 0; j < env.pool_len[pi]; ++j) snap.pools[pi * 9 + j] = env.pools[pi][j];
    }
    snap.stock[0] = env.stock[0][0];
    snap.stock[1] = env.stock[0][1];
    snap.stock[2] = env.stock[0][2];
    snap.stock[3] = env.stock[1][0];
    snap.stock[4] = env.stock[1][1];
    snap.stock[5] = env.stock[1][2];

    snap.offer_count = env.offer_count;
    for (int i = 0; i < env.offer_count; ++i) {
        for (int j = 0; j < 7; ++j) snap.offer_rows[i * 7 + j] = env.offer[i][j];
    }
    snap.seen_mask = env.seen_mask;
    snap.ev_opt_count = env.ev_opt_count;
    for (int i = 0; i < env.ev_opt_count; ++i) snap.ev_options[i] = env.ev_options[i];

    for (int i = 0; i < BELIEF_DIM; ++i) {
        snap.eBel[i] = env.eBel[i];
        snap.cBel[i] = env.cBel[i];
    }
    for (int i = 0; i < NUM_NOTES; ++i) snap.notes[i] = env.notes[i];

    snap.goods_count = env.goods_count;
    for (int i = 0; i < env.goods_count; ++i) {
        const ShopGoodC& g = env.goods[i];
        int32_t* gr = snap.goods_rows + i * 10;
        gr[0] = g.sid; gr[1] = g.is_note; gr[2] = g.note_id; gr[3] = g.quantity;
        gr[4] = g.base_price; gr[5] = g.price; gr[6] = g.role;
        gr[7] = g.generation; gr[8] = g.cause; gr[9] = g.purchased;
    }
    snap.shelf_generation = env.shelf_generation;
    snap.shelf_cause = env.shelf_cause;
    snap.ev_disabled_count = env.ev_disabled_count;
    for (int i = 0; i < env.ev_disabled_count; ++i) snap.ev_disabled[i] = env.ev_disabled[i];
    snap.event_option_cnt = env.event_option_cnt;
    snap.steps = env.steps;
}

int sample_belief_21(const double* bel, PyMT19937& rng) {
    double total = 0.0;
    int last_pos = 0;
    for (int i = 0; i < BELIEF_DIM; ++i) {
        if (bel[i] > 0.0) {
            total += bel[i];
            last_pos = i;
        }
    }
    if (total <= 0.0) return 0;
    double u = rng.random() * total;
    double acc = 0.0;
    for (int i = 0; i < BELIEF_DIM; ++i) {
        if (bel[i] <= 0.0) continue;
        acc += bel[i];
        if (u < acc) return i;
    }
    return last_pos;
}

}  // namespace
}  // namespace stella_native

// ============================================================================
// Exported C ABI Implementation
// ============================================================================

using namespace stella_native;

STELLA_SIM_API int32_t stella_sim_abi_version() {
    return STELLA_SIM_ABI_VER;
}

STELLA_SIM_API void* stella_sim_create_episodes(
    int32_t batch_size,
    const int32_t* initial_pools_36,
    const int32_t* initial_supply_13,
    int32_t n_D, const int32_t* pool_D,
    int32_t n_C, const int32_t* pool_C,
    int32_t n_N, const int32_t* pool_N,
    int32_t g_count,
    const int32_t* group_tier_offsets,
    const int32_t* tier_req_offsets,
    const int32_t* req_note_idx,
    const int32_t* req_cnt,
    const int32_t* tier_scores,
    const ObjectiveConfigC* obj_cfg,
    int32_t pot_budget,
    int32_t note_budget,
    const uint64_t* core_seeds,
    const uint64_t* note_seeds
) {
    if (batch_size <= 0) return nullptr;
    auto* handle = new BatchHandle();
    handle->cfg = build_config(
        n_D, pool_D, n_C, pool_C, n_N, pool_N,
        g_count, group_tier_offsets, tier_req_offsets, req_note_idx, req_cnt, tier_scores,
        obj_cfg, pot_budget, note_budget
    );
    handle->envs.resize(static_cast<size_t>(batch_size));

    int32_t init_cap = 0;
    for (int i = 0; i < 36; ++i) init_cap += initial_pools_36[i];

    for (int b = 0; b < batch_size; ++b) {
        SimEnv& env = handle->envs[static_cast<size_t>(b)];
        std::memset(&env, 0, sizeof(SimEnv));

        env.core_rng.seed_u64(core_seeds[b]);
        env.note_rng.seed_u64(note_seeds[b]);

        // Initial core public state (exact stella_sim.initial_from_pools)
        env.phase = PHASE_ADVANCE;
        env.node = 1;
        env.floor = 0;
        env.h_count = 0;
        int off = 0;
        for (int pi = 0; pi < 6; ++pi) {
            env.pool_len[pi] = POOL_LENGTHS[pi];
            for (int j = 0; j < POOL_LENGTHS[pi]; ++j) {
                env.pools[pi][j] = initial_pools_36[off++];
            }
        }
        env.cap = init_cap;
        env.P = 0;
        env.Q = 0;
        env.h = 0;
        env.eBel[0] = 1.0;
        env.cBel[0] = 1.0;
        env.coins = 400;
        env.freeEnhance = 1;
        env.paidIndex = 0;
        env.restocks = 2;
        env.firstInitial = 0;
        env.shopReturnPhase = RET_ADVANCE;
        env.shopOrdinal = 0;
        env.event_option_cnt = -1;

        // Exact nk.initial(setup, config, note_rng):
        // 1. new_latent(note_rng)
        // 2. apply auxiliary supply
        // 3. run opening reward (1 package)
        new_note_latent(env, env.note_rng);
        for (int j = 0; j < NUM_NOTES; ++j) env.notes[j] = initial_supply_13[j];
        env.supply_issued = 1;
        run_opening_note_reward(env, *handle->cfg);

        // Exact sim.sample_latent(core, core_rng) on initial singleton beliefs ((0,0,1),)
        // NOTE: In Python, _weighted_fraction(rng, (Fraction(1),)) calls _weighted_int(rng, (1,))
        // -> rng.randrange(1) -> _randbelow(1) -> getrandbits(1) (consumes MT19937 words!)
        // Doing the exact same 2 calls preserves 100.00% bit-exact MT19937 state alignment!
        int32_t w1[1] = {1};
        (void)weighted_int32(env.core_rng, w1, 1);
        (void)weighted_int32(env.core_rng, w1, 1);
        env.gE = 0;
        env.fE = 0;
        env.gC = 0;
        env.fC = 0;

        if (!drain_forced(env, *handle->cfg)) {
            delete handle;
            return nullptr;
        }
    }

    return static_cast<void*>(handle);
}

STELLA_SIM_API void* stella_sim_spawn_from_public(
    const PublicSnapshotC* snapshot,
    int32_t n_D, const int32_t* pool_D,
    int32_t n_C, const int32_t* pool_C,
    int32_t n_N, const int32_t* pool_N,
    int32_t g_count,
    const int32_t* group_tier_offsets,
    const int32_t* tier_req_offsets,
    const int32_t* req_note_idx,
    const int32_t* req_cnt,
    const int32_t* tier_scores,
    const ObjectiveConfigC* obj_cfg,
    int32_t pot_budget,
    int32_t note_budget,
    int32_t n_note_candidates,
    const int32_t* note_candidates,
    const double* note_weights,
    int32_t n_processed_floors,
    const int32_t* processed_floors,
    int32_t num_particles,
    uint64_t crn_seed
) {
    if (snapshot == nullptr || num_particles <= 0) return nullptr;
    auto* handle = new BatchHandle();
    handle->cfg = build_config(
        n_D, pool_D, n_C, pool_C, n_N, pool_N,
        g_count, group_tier_offsets, tier_req_offsets, req_note_idx, req_cnt, tier_scores,
        obj_cfg, pot_budget, note_budget
    );
    handle->envs.resize(static_cast<size_t>(num_particles));

    // Precompute cumulative weights for note posterior candidates if supplied
    std::vector<double> cand_cdf;
    if (n_note_candidates > 0 && note_candidates != nullptr && note_weights != nullptr) {
        cand_cdf.resize(static_cast<size_t>(n_note_candidates));
        double total = 0.0;
        for (int i = 0; i < n_note_candidates; ++i) {
            total += (note_weights[i] > 0.0 ? note_weights[i] : 0.0);
            cand_cdf[static_cast<size_t>(i)] = total;
        }
        if (total > 0.0) {
            for (int i = 0; i < n_note_candidates; ++i) cand_cdf[static_cast<size_t>(i)] /= total;
            cand_cdf.back() = 1.0;
        } else {
            cand_cdf.clear();
        }
    }

    // Derive processed battle floors from public node when not explicitly supplied
    int32_t fallback_floors[16];
    int fallback_len = 0;
    int max_ri = snapshot->node - 1;
    if (max_ri > ROUTE_LEN) max_ri = ROUTE_LEN;
    for (int ri = 0; ri < max_ri; ++ri) {
        if (ROUTE_KIND[ri] == 0 && fallback_len < 16) {
            fallback_floors[fallback_len++] = ROUTE_FLOOR[ri];
        }
    }

    for (int p = 0; p < num_particles; ++p) {
        SimEnv& env = handle->envs[static_cast<size_t>(p)];
        std::memset(&env, 0, sizeof(SimEnv));
        copy_public_snapshot_to_env(*snapshot, env);
        // G2 normalization: live MAA observation.py leaves shopReturnPhase="ADVANCE" at F20 shop 4
        if (env.shopOrdinal == 4 && (env.phase == PHASE_SHOP || env.phase == PHASE_SHOP_UNSEEN)) {
            env.shopReturnPhase = RET_END;
        }

        uint64_t p_u64 = static_cast<uint64_t>(p);
        uint64_t latent_seed = splitmix64(crn_seed ^ (p_u64 * 0x9E3779B97F4A7C15ULL + 0x1111111111111111ULL));
        uint64_t core_seed   = splitmix64(crn_seed ^ (p_u64 * 0x9E3779B97F4A7C15ULL + 0x2222222222222222ULL));
        uint64_t note_seed   = splitmix64(crn_seed ^ (p_u64 * 0x9E3779B97F4A7C15ULL + 0x3333333333333333ULL));

        PyMT19937 lat_rng;
        lat_rng.seed_u64(latent_seed);

        // 1. Sample core latent strictly from public eBel & cBel
        int e_idx = sample_belief_21(env.eBel, lat_rng);
        idx_to_gf(e_idx, env.gE, env.fE);
        int c_idx = sample_belief_21(env.cBel, lat_rng);
        idx_to_gf(c_idx, env.gC, env.fC);

        // 2. Sample note latent strictly from public belief (exact candidate table or floor-consistent prior)
        if (!cand_cdf.empty()) {
            double u = lat_rng.random();
            auto it = std::upper_bound(cand_cdf.begin(), cand_cdf.end(), u);
            int ci = static_cast<int>(it - cand_cdf.begin());
            if (ci >= n_note_candidates) ci = n_note_candidates - 1;
            const int32_t* row = note_candidates + ci * NOTE_CAND_STRIDE;
            env.bonus_budget = row[0];
            env.early_extra_floor = row[1];
            env.middle_extra_floor = row[2];
            env.late_extra_0 = row[3];
            env.late_extra_1 = row[4];
            env.surprise_used = row[5];
            env.surprise_failures = row[6];
            env.boss_need_recovery = static_cast<uint8_t>(row[7] ? 1 : 0);
            env.opening_issued = static_cast<uint8_t>(row[8] ? 1 : 0);
            env.supply_issued = static_cast<uint8_t>(row[9] ? 1 : 0);
            for (int j = 0; j < NUM_NOTES; ++j) env.type_counts_B[j] = row[10 + j];
            for (int j = 0; j < NUM_NOTES; ++j) env.type_counts_E[j] = row[23 + j];
            env.processed_len = (n_processed_floors > 16) ? 16 : (n_processed_floors < 0 ? 0 : n_processed_floors);
            for (int i = 0; i < env.processed_len; ++i) env.processed_floors[i] = processed_floors[i];
        } else {
            // Minimal public snapshot fallback (no note_history): sample from exact prior consistent with node/floor
            new_note_latent(env, lat_rng);
            env.supply_issued = 1;
            env.opening_issued = (env.node > 1) ? 1 : 0;
            // Simulate prior opening + already-passed battle floors to produce consistent hidden counters
            if (env.opening_issued) {
                (void)draw_note_type(env, *handle->cfg, true, lat_rng);
                (void)draw_surprise(env, lat_rng);
            }
            env.processed_len = fallback_len;
            for (int i = 0; i < fallback_len; ++i) {
                int fl = fallback_floors[i];
                env.processed_floors[i] = fl;
                int pkgs = 1;
                if (fl == 6 || fl == 13 || fl == 20) {
                    bool ok = env.boss_need_recovery ? true : (lat_rng.randrange(5) < 3);
                    env.boss_need_recovery = ok ? 0 : 1;
                    pkgs = ok ? 5 : 2;
                } else if (fl == 1 || fl == 3 || fl == 4) {
                    pkgs = (fl == env.early_extra_floor) ? 2 : 1;
                } else if (fl == 7 || fl == 8 || fl == 10 || fl == 11) {
                    pkgs = (fl == env.middle_extra_floor) ? 2 : 1;
                } else {
                    pkgs = (fl == env.late_extra_0 || fl == env.late_extra_1) ? 2 : 1;
                }
                for (int k = 0; k < pkgs; ++k) {
                    (void)draw_note_type(env, *handle->cfg, true, lat_rng);
                    (void)draw_surprise(env, lat_rng);
                }
                if (fl == 18 && env.opening_issued && i == 12) {
                    env.surprise_used = 4;
                    env.surprise_failures = 0;
                }
            }
        }

        // 3. Seed independent future RNG streams for this particle
        env.core_rng.seed_u64(core_seed);
        env.note_rng.seed_u64(note_seed);

        // 4. Drain if snapshot was in a forced phase; always compute legal actions
        if (!drain_forced(env, *handle->cfg)) {
            delete handle;
            return nullptr;
        }
    }

    return static_cast<void*>(handle);
}

STELLA_SIM_API void* stella_sim_clone_batch(const void* src_handle, int32_t k_copies) {
    if (src_handle == nullptr || k_copies <= 0) return nullptr;
    const auto* src = static_cast<const BatchHandle*>(src_handle);
    size_t src_b = src->envs.size();
    auto* dst = new BatchHandle();
    dst->cfg = src->cfg;
    dst->envs.resize(src_b * static_cast<size_t>(k_copies));
    for (int32_t c = 0; c < k_copies; ++c) {
        std::memcpy(
            dst->envs.data() + static_cast<size_t>(c) * src_b,
            src->envs.data(),
            src_b * sizeof(SimEnv)
        );
    }
    return static_cast<void*>(dst);
}

STELLA_SIM_API void* stella_sim_clone_indices(const void* src_handle, int32_t n_indices, const int32_t* indices) {
    if (src_handle == nullptr || n_indices <= 0 || indices == nullptr) return nullptr;
    const auto* src = static_cast<const BatchHandle*>(src_handle);
    int32_t src_b = static_cast<int32_t>(src->envs.size());
    auto* dst = new BatchHandle();
    dst->cfg = src->cfg;
    dst->envs.resize(static_cast<size_t>(n_indices));
    for (int32_t i = 0; i < n_indices; ++i) {
        int32_t idx = indices[i];
        if (idx < 0 || idx >= src_b) {
            delete dst;
            return nullptr;
        }
        std::memcpy(&dst->envs[static_cast<size_t>(i)], &src->envs[static_cast<size_t>(idx)], sizeof(SimEnv));
    }
    return static_cast<void*>(dst);
}

STELLA_SIM_API void stella_sim_destroy(void* handle) {
    if (handle != nullptr) {
        delete static_cast<BatchHandle*>(handle);
    }
}

STELLA_SIM_API int32_t stella_sim_batch_size(const void* handle) {
    if (handle == nullptr) return 0;
    return static_cast<int32_t>(static_cast<const BatchHandle*>(handle)->envs.size());
}

STELLA_SIM_API int32_t stella_sim_get_active(
    const void* handle,
    int32_t* out_active_indices,
    uint8_t* out_done_mask
) {
    if (handle == nullptr) return 0;
    const auto* bh = static_cast<const BatchHandle*>(handle);
    int32_t B = static_cast<int32_t>(bh->envs.size());
    int32_t n_act = 0;
    for (int32_t i = 0; i < B; ++i) {
        const SimEnv& e = bh->envs[static_cast<size_t>(i)];
        bool done = (e.phase == PHASE_END || e.runtime_error != 0);
        if (out_done_mask != nullptr) out_done_mask[i] = done ? 1 : 0;
        if (!done) {
            if (out_active_indices != nullptr) out_active_indices[n_act] = i;
            ++n_act;
        }
    }
    return n_act;
}

STELLA_SIM_API void stella_sim_get_status(
    const void* handle,
    int32_t* out_phases,
    int32_t* out_floors,
    int32_t* out_coins,
    int32_t* out_steps,
    int32_t* out_act_counts,
    int32_t* out_pure_counts
) {
    if (handle == nullptr) return;
    const auto* bh = static_cast<const BatchHandle*>(handle);
    int32_t B = static_cast<int32_t>(bh->envs.size());
    for (int32_t i = 0; i < B; ++i) {
        const SimEnv& e = bh->envs[static_cast<size_t>(i)];
        if (out_phases) out_phases[i] = e.phase;
        if (out_floors) out_floors[i] = e.floor;
        if (out_coins) out_coins[i] = e.coins;
        if (out_steps) out_steps[i] = e.steps;
        if (out_act_counts) out_act_counts[i] = e.act_count;
        if (out_pure_counts) out_pure_counts[i] = e.pure_act_count > 0 ? e.pure_act_count : 1;
    }
}

STELLA_SIM_API void stella_sim_measure_encode(
    const void* handle,
    int32_t n_active,
    const int32_t* active_indices,
    int32_t* out_total_actions,
    int32_t* out_total_pure
) {
    if (handle == nullptr) {
        if (out_total_actions) *out_total_actions = 0;
        if (out_total_pure) *out_total_pure = 0;
        return;
    }
    const auto* bh = static_cast<const BatchHandle*>(handle);
    int32_t B = static_cast<int32_t>(bh->envs.size());
    int32_t tot_a = 0, tot_p = 0;
    for (int32_t i = 0; i < n_active; ++i) {
        int32_t idx = active_indices[i];
        if (idx < 0 || idx >= B) continue;
        const SimEnv& e = bh->envs[static_cast<size_t>(idx)];
        tot_a += e.act_count;
        tot_p += (e.pure_act_count > 0 ? e.pure_act_count : 1);
    }
    if (out_total_actions) *out_total_actions = tot_a;
    if (out_total_pure) *out_total_pure = tot_p;
}

STELLA_SIM_API void stella_sim_batch_encode_menus(
    const void* handle,
    int32_t n_active,
    const int32_t* active_indices,
    float* out_cond_state,
    float* out_cond_actions,
    float* out_pure_rows,
    int64_t* out_joint_to_pure,
    int32_t* out_act_offsets,
    int32_t* out_pure_offsets
) {
    if (handle == nullptr) return;
    const auto* bh = static_cast<const BatchHandle*>(handle);
    const BatchConfig& cfg = *bh->cfg;
    int32_t B = static_cast<int32_t>(bh->envs.size());

    int32_t a_off = 0;
    int32_t p_off = 0;
    out_act_offsets[0] = 0;
    out_pure_offsets[0] = 0;

    for (int32_t k = 0; k < n_active; ++k) {
        int32_t idx = active_indices[k];
        if (idx < 0 || idx >= B) {
            out_act_offsets[k + 1] = a_off;
            out_pure_offsets[k + 1] = p_off;
            continue;
        }
        const SimEnv& env = bh->envs[static_cast<size_t>(idx)];
        int32_t na = env.act_count;
        int32_t np_emit = env.pure_act_count > 0 ? env.pure_act_count : 1;

        encode_pure_env(env, out_pure_rows + static_cast<size_t>(p_off) * PURE_FEATURE_DIM);
        encode_joint_env(
            env, cfg,
            out_cond_state + static_cast<size_t>(k) * COND_STATE_DIM,
            out_cond_actions + static_cast<size_t>(a_off) * COND_ACTION_DIM
        );
        for (int32_t j = 0; j < na; ++j) {
            out_joint_to_pure[a_off + j] = static_cast<int64_t>(env.joint_to_pure[j]);
        }

        a_off += na;
        p_off += np_emit;
        out_act_offsets[k + 1] = a_off;
        out_pure_offsets[k + 1] = p_off;
    }
}

STELLA_SIM_API int32_t stella_sim_batch_step(
    void* handle,
    int32_t n_active,
    const int32_t* active_indices,
    const int32_t* chosen_action_indices,
    uint8_t* out_done_mask
) {
    if (handle == nullptr) return -1;
    auto* bh = static_cast<BatchHandle*>(handle);
    const BatchConfig& cfg = *bh->cfg;
    int32_t B = static_cast<int32_t>(bh->envs.size());

    for (int32_t k = 0; k < n_active; ++k) {
        int32_t idx = active_indices[k];
        if (idx < 0 || idx >= B) return -1;
        SimEnv& env = bh->envs[static_cast<size_t>(idx)];
        if (env.phase == PHASE_END) continue;
        if (!step_env_single(env, cfg, chosen_action_indices[k])) {
            return env.runtime_error != 0 ? -2 : -1;
        }
    }

    int32_t rem_active = 0;
    for (int32_t i = 0; i < B; ++i) {
        const SimEnv& e = bh->envs[static_cast<size_t>(i)];
        bool done = (e.phase == PHASE_END || e.runtime_error != 0);
        if (out_done_mask != nullptr) out_done_mask[i] = done ? 1 : 0;
        if (!done) ++rem_active;
    }
    return rem_active;
}

STELLA_SIM_API void stella_sim_batch_terminal_eval(
    const void* handle,
    int32_t n_indices,
    const int32_t* indices,
    TerminalEvalC* out_evals
) {
    if (handle == nullptr || out_evals == nullptr) return;
    const auto* bh = static_cast<const BatchHandle*>(handle);
    const BatchConfig& cfg = *bh->cfg;
    int32_t B = static_cast<int32_t>(bh->envs.size());

    if (n_indices <= 0 || indices == nullptr) {
        for (int32_t i = 0; i < B; ++i) {
            eval_terminal_env(bh->envs[static_cast<size_t>(i)], cfg, out_evals[i]);
        }
    } else {
        for (int32_t k = 0; k < n_indices; ++k) {
            int32_t idx = indices[k];
            if (idx >= 0 && idx < B) {
                eval_terminal_env(bh->envs[static_cast<size_t>(idx)], cfg, out_evals[k]);
            }
        }
    }
}

STELLA_SIM_API int32_t stella_sim_inspect_env(
    const void* handle,
    int32_t env_idx,
    EnvInspectC* out_inspect
) {
    if (handle == nullptr || out_inspect == nullptr) return -1;
    const auto* bh = static_cast<const BatchHandle*>(handle);
    if (env_idx < 0 || env_idx >= static_cast<int32_t>(bh->envs.size())) return -1;

    const SimEnv& env = bh->envs[static_cast<size_t>(env_idx)];
    copy_env_to_public_snapshot(env, out_inspect->pub);
    out_inspect->act_count = env.act_count;
    for (int i = 0; i < env.act_count; ++i) {
        int32_t* dst = out_inspect->actions + i * 5;
        dst[0] = env.actions[i].kind;
        dst[1] = env.actions[i].index;
        dst[2] = env.actions[i].price;
        dst[3] = env.actions[i].type;
        dst[4] = env.actions[i].sid;
        out_inspect->joint_to_pure[i] = env.joint_to_pure[i];
    }
    out_inspect->pure_act_count = env.pure_act_count;
    for (int i = 0; i < env.pure_act_count; ++i) {
        int32_t* dst = out_inspect->pure_actions + i * 4;
        dst[0] = env.pure_actions[i].kind;
        dst[1] = env.pure_actions[i].index;
        dst[2] = env.pure_actions[i].price;
        dst[3] = env.pure_actions[i].type;
    }
    return 0;
}

STELLA_SIM_API int32_t stella_sim_set_strict_live_events(
    void* handle,
    int32_t strict_live_events
) {
    if (handle == nullptr) return -1;
    auto* bh = static_cast<BatchHandle*>(handle);
    auto new_cfg = std::make_shared<BatchConfig>(*bh->cfg);
    new_cfg->strict_live_events = strict_live_events ? 1 : 0;
    bh->cfg = new_cfg;
    for (auto& env : bh->envs) {
        recompute_legal_actions(env, *bh->cfg);
    }
    return 0;
}

STELLA_SIM_API int32_t stella_sim_set_allow_buy_note(
    void* handle,
    int32_t allow_buy_note
) {
    if (handle == nullptr) return -1;
    auto* bh = static_cast<BatchHandle*>(handle);
    auto new_cfg = std::make_shared<BatchConfig>(*bh->cfg);
    new_cfg->allow_buy_note = allow_buy_note ? 1 : 0;
    bh->cfg = new_cfg;
    for (auto& env : bh->envs) {
        recompute_legal_actions(env, *bh->cfg);
    }
    return 0;
}

// ============================================================================
// Exported C ABI: Native Neural Policy & Fused In-C++ Rollout Loop
// ============================================================================

namespace {

inline stella_nn::StellaNNModelConfig to_nn_cfg(const NNModelConfigC& c) {
    stella_nn::StellaNNModelConfig out;
    out.width = c.width;
    out.state_blocks = c.state_blocks;
    out.action_blocks = c.action_blocks;
    out.pure_root_dim = c.pure_root_dim;
    out.pure_action_dim = c.pure_action_dim;
    out.cond_state_dim = c.cond_state_dim;
    out.cond_action_dim = c.cond_action_dim;
    out.tail_hidden_dim = c.tail_hidden_dim;
    out.head_hidden_dim = c.head_hidden_dim;
    out.max_coins = c.max_coins;
    out.eff_scale = c.eff_scale;
    out.precision_mode = c.precision_mode;
    out.dual_stage_head = c.dual_stage_head;
    out.stage_gate_dim = c.stage_gate_dim;
    return out;
}

}  // namespace

STELLA_SIM_API void stella_nn_cpu_caps(int32_t out_caps[3]) {
    if (out_caps == nullptr) return;
    stella_nn::CpuCaps c = stella_nn::detect_cpu_caps();
    out_caps[0] = c.avx2 ? 1 : 0;
    out_caps[1] = c.fma ? 1 : 0;
    out_caps[2] = c.f16c ? 1 : 0;
}

STELLA_SIM_API uint64_t stella_nn_expected_floats(const NNModelConfigC* cfg) {
    if (cfg == nullptr) return 0;
    return static_cast<uint64_t>(stella_nn::StellaNNModel::expected_weight_floats(to_nn_cfg(*cfg)));
}

STELLA_SIM_API void* stella_nn_create(
    const NNModelConfigC* cfg,
    const float* flat_weights,
    uint64_t n_floats,
    const float* route_table_564,
    const float* event_prob_348,
    const float* event_delta_348
) {
    if (cfg == nullptr || flat_weights == nullptr) return nullptr;
    auto* model = new stella_nn::StellaNNModel();
    if (!model->load_from_flat(
            to_nn_cfg(*cfg), flat_weights, static_cast<size_t>(n_floats),
            route_table_564, event_prob_348, event_delta_348)) {
        delete model;
        return nullptr;
    }
    return static_cast<void*>(model);
}

STELLA_SIM_API void stella_nn_destroy(void* nn_handle) {
    if (nn_handle != nullptr) {
        delete static_cast<stella_nn::StellaNNModel*>(nn_handle);
    }
}

STELLA_SIM_API int32_t stella_nn_forward_batch(
    const void* nn_handle,
    int32_t B,
    const float* pure_rows,
    const int32_t* pure_offsets,
    const float* cond_state,
    int32_t in_cs_dim,
    const float* cond_actions,
    int32_t in_ca_dim,
    const int64_t* joint_to_pure,
    const int32_t* act_offsets,
    int32_t rollout_only,
    int32_t num_threads,
    float* out_scores,
    int32_t* out_chosen,
    float* out_v_state,
    float* out_adv_delta,
    float* out_state_probs,
    float* out_action_probs
) {
    if (nn_handle == nullptr || B < 0) return -1;
    if (B == 0) return 0;
    if (pure_rows == nullptr || pure_offsets == nullptr || cond_state == nullptr ||
        cond_actions == nullptr || joint_to_pure == nullptr || act_offsets == nullptr) {
        return -1;
    }

#if defined(_OPENMP)
    int prev_threads = omp_get_max_threads();
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif

    const auto* model = static_cast<const stella_nn::StellaNNModel*>(nn_handle);
    thread_local stella_nn::ForwardScratch sc;
    stella_nn::ForwardOutputView out;
    out.out_scores = out_scores;
    out.out_chosen = out_chosen;
    out.out_v_state = out_v_state;
    out.out_adv_delta = out_adv_delta;
    out.out_state_probs = out_state_probs;
    out.out_action_probs = out_action_probs;
    model->forward_batch(
        B, pure_rows, pure_offsets,
        cond_state, in_cs_dim,
        cond_actions, in_ca_dim,
        joint_to_pure, act_offsets,
        rollout_only != 0, out, sc
    );

#if defined(_OPENMP)
    if (num_threads > 0) omp_set_num_threads(prev_threads);
#endif
    return 0;
}

STELLA_SIM_API int32_t stella_nn_predict_state_value_batch(
    const void* nn_handle,
    int32_t B,
    const float* pure_rows,
    const int32_t* pure_offsets,
    const float* cond_state,
    int32_t in_cs_dim,
    int32_t num_threads,
    float* out_v_state,
    float* out_state_probs
) {
    if (nn_handle == nullptr || B < 0) return -1;
    if (B == 0) return 0;
    if (pure_rows == nullptr || pure_offsets == nullptr || cond_state == nullptr) {
        return -1;
    }

#if defined(_OPENMP)
    int prev_threads = omp_get_max_threads();
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif

    const auto* model = static_cast<const stella_nn::StellaNNModel*>(nn_handle);
    thread_local stella_nn::ForwardScratch sc;
    model->predict_state_value_batch(
        B, pure_rows, pure_offsets,
        cond_state, in_cs_dim,
        out_v_state, out_state_probs, sc
    );

#if defined(_OPENMP)
    if (num_threads > 0) omp_set_num_threads(prev_threads);
#endif
    return 0;
}

STELLA_SIM_API int32_t stella_sim_rollout_to_end_fused(
    void* sim_handle,
    const void* nn_handle,
    int32_t max_steps,
    double deadline_ms,
    int32_t num_threads,
    int32_t return_leaf_val,
    uint8_t* out_done_mask,
    TerminalEvalC* out_evals,
    float* out_leaf_v_state,
    float* out_leaf_state_probs,
    RolloutSummaryC* out_summary
) {
    if (sim_handle == nullptr || nn_handle == nullptr) return -1;
    auto* bh = static_cast<BatchHandle*>(sim_handle);
    const auto* model = static_cast<const stella_nn::StellaNNModel*>(nn_handle);
    const BatchConfig& cfg = *bh->cfg;
    const int32_t B = static_cast<int32_t>(bh->envs.size());

    if (B == 0) {
        if (out_summary != nullptr) {
            std::memset(out_summary, 0, sizeof(RolloutSummaryC));
        }
        return 0;
    }

    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    if (out_evals != nullptr) {
        std::memset(out_evals, 0, static_cast<size_t>(B) * sizeof(TerminalEvalC));
    }
    if (out_leaf_v_state != nullptr) {
        for (int32_t i = 0; i < B; ++i) out_leaf_v_state[i] = nan_f;
    }
    if (out_leaf_state_probs != nullptr) {
        for (int32_t i = 0; i < B * 3; ++i) out_leaf_state_probs[i] = nan_f;
    }

    std::vector<uint8_t> done_local;
    uint8_t* done_ptr = out_done_mask;
    if (done_ptr == nullptr) {
        done_local.assign(static_cast<size_t>(B), 0);
        done_ptr = done_local.data();
    }
    std::vector<double> vals(static_cast<size_t>(B), 0.0);
    std::vector<float> gprobs(static_cast<size_t>(B), 0.0f);

    auto is_done_fn = [&](int i) -> bool {
        const SimEnv& env = bh->envs[static_cast<size_t>(i)];
        return env.phase == PHASE_END || env.runtime_error != 0;
    };
    auto act_count_fn = [&](int i) -> int {
        return bh->envs[static_cast<size_t>(i)].act_count;
    };
    auto pure_count_fn = [&](int i) -> int {
        int pc = bh->envs[static_cast<size_t>(i)].pure_act_count;
        return pc > 0 ? pc : 1;
    };
    auto encode_one_fn = [&](int i, float* cs160, float* ca_rows, float* p_rows, int64_t* j2p) {
        const SimEnv& env = bh->envs[static_cast<size_t>(i)];
        encode_pure_env(env, p_rows);
        encode_joint_env(env, cfg, cs160, ca_rows);
        for (int j = 0; j < env.act_count; ++j) {
            j2p[j] = static_cast<int64_t>(env.joint_to_pure[j]);
        }
    };
    auto step_one_fn = [&](int i, int chosen_idx) -> bool {
        SimEnv& env = bh->envs[static_cast<size_t>(i)];
        if (env.phase == PHASE_END || env.runtime_error != 0) return true;
        if (!step_env_single(env, cfg, chosen_idx)) return true;
        return env.phase == PHASE_END || env.runtime_error != 0;
    };
    auto eval_term_fn = [&](int i, double& out_r, float& out_g, int32_t& out_m6, int32_t& out_c1) {
        TerminalEvalC te;
        eval_terminal_env(bh->envs[static_cast<size_t>(i)], cfg, te);
        if (out_evals != nullptr) out_evals[i] = te;
        out_r = te.tiered_reward;
        out_g = te.mod_graduated ? 1.0f : 0.0f;
        out_m6 = te.mod_all_must6;
        out_c1 = te.mod_all_concerto_lv1;
    };

    stella_nn::RolloutSummaryC sm = stella_nn::rollout_to_end_fused(
        B, *model, max_steps, deadline_ms, num_threads, return_leaf_val != 0,
        vals.data(), gprobs.data(), done_ptr,
        is_done_fn, act_count_fn, pure_count_fn, encode_one_fn, step_one_fn, eval_term_fn,
        out_leaf_state_probs
    );

    for (int32_t i = 0; i < B; ++i) {
        if (bh->envs[static_cast<size_t>(i)].runtime_error != 0) {
            return -2;
        }
    }

    if (return_leaf_val != 0 && out_leaf_v_state != nullptr) {
        for (int32_t i = 0; i < B; ++i) {
            if (done_ptr[i] == 0) {
                out_leaf_v_state[i] = static_cast<float>(vals[static_cast<size_t>(i)]);
            }
        }
    }

    if (out_summary != nullptr) {
        out_summary->steps_executed = sm.steps_executed;
        out_summary->nn_forwards = sm.nn_forwards;
        out_summary->trivial_steps = sm.trivial_steps;
        out_summary->timed_out = sm.timed_out;
        out_summary->completed_envs = sm.completed_envs;
        out_summary->elapsed_ms = sm.elapsed_ms;
    }
    return 0;
}

// ============================================================================
// Exported C ABI: 0.55M L3-Resident Rollout Tiny-Net & Fused Rollout Loop
// ============================================================================

namespace {

inline stella_nn::StellaTinyNNConfig to_tiny_nn_cfg(const TinyNNModelConfigC& c) {
    stella_nn::StellaTinyNNConfig out;
    out.pure_state_dim = c.pure_state_dim;
    out.pure_action_dim = c.pure_action_dim;
    out.cond_state_dim = c.cond_state_dim;
    out.cond_action_dim = c.cond_action_dim;
    out.root_dim = c.root_dim;
    out.root_hidden = c.root_hidden;
    out.root_blocks = c.root_blocks;
    out.act_dim = c.act_dim;
    out.act_hidden = c.act_hidden;
    out.act_blocks = c.act_blocks;
    out.has_aux_head = c.has_aux_head;
    out.aux_hidden = c.aux_hidden;
    out.precision_mode = c.precision_mode;
    return out;
}

}  // namespace

STELLA_SIM_API uint64_t stella_tiny_nn_expected_floats(const TinyNNModelConfigC* cfg) {
    if (cfg == nullptr) return 0;
    return static_cast<uint64_t>(stella_nn::StellaTinyNNModel::expected_weight_floats(to_tiny_nn_cfg(*cfg)));
}

STELLA_SIM_API void* stella_tiny_nn_create(
    const TinyNNModelConfigC* cfg,
    const float* flat_weights,
    uint64_t n_floats
) {
    if (cfg == nullptr || flat_weights == nullptr) return nullptr;
    auto* model = new stella_nn::StellaTinyNNModel();
    if (!model->load_from_flat(to_tiny_nn_cfg(*cfg), flat_weights, static_cast<size_t>(n_floats))) {
        delete model;
        return nullptr;
    }
    return static_cast<void*>(model);
}

STELLA_SIM_API void stella_tiny_nn_destroy(void* tiny_nn_handle) {
    if (tiny_nn_handle != nullptr) {
        delete static_cast<stella_nn::StellaTinyNNModel*>(tiny_nn_handle);
    }
}

STELLA_SIM_API int32_t stella_tiny_nn_forward_batch(
    const void* tiny_nn_handle,
    int32_t B,
    const float* pure_rows,
    const int32_t* pure_offsets,
    const float* cond_state,
    int32_t in_cs_dim,
    const float* cond_actions,
    int32_t in_ca_dim,
    const int64_t* joint_to_pure,
    const int32_t* act_offsets,
    int32_t rollout_only,
    int32_t num_threads,
    float* out_scores,
    int32_t* out_chosen,
    float* out_v_state,
    float* out_adv_delta,
    float* out_state_probs
) {
    if (tiny_nn_handle == nullptr || B < 0) return -1;
    if (B == 0) return 0;
    if (pure_rows == nullptr || pure_offsets == nullptr || cond_state == nullptr ||
        cond_actions == nullptr || joint_to_pure == nullptr || act_offsets == nullptr) {
        return -1;
    }

#if defined(_OPENMP)
    int prev_threads = omp_get_max_threads();
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif

    const auto* model = static_cast<const stella_nn::StellaTinyNNModel*>(tiny_nn_handle);
    thread_local stella_nn::TinyForwardScratch sc;
    stella_nn::ForwardOutputView out;
    out.out_scores = out_scores;
    out.out_chosen = out_chosen;
    out.out_v_state = out_v_state;
    out.out_adv_delta = out_adv_delta;
    out.out_state_probs = out_state_probs;
    model->forward_batch(
        B, pure_rows, pure_offsets,
        cond_state, in_cs_dim,
        cond_actions, in_ca_dim,
        joint_to_pure, act_offsets,
        rollout_only != 0, out, sc
    );

#if defined(_OPENMP)
    if (num_threads > 0) omp_set_num_threads(prev_threads);
#endif
    return 0;
}

STELLA_SIM_API int32_t stella_tiny_nn_predict_state_value_batch(
    const void* tiny_nn_handle,
    int32_t B,
    const float* pure_rows,
    const int32_t* pure_offsets,
    const float* cond_state,
    int32_t in_cs_dim,
    int32_t num_threads,
    float* out_v_state,
    float* out_state_probs
) {
    if (tiny_nn_handle == nullptr || B < 0) return -1;
    if (B == 0) return 0;
    if (pure_rows == nullptr || pure_offsets == nullptr || cond_state == nullptr) {
        return -1;
    }

#if defined(_OPENMP)
    int prev_threads = omp_get_max_threads();
    if (num_threads > 0) omp_set_num_threads(num_threads);
#endif

    const auto* model = static_cast<const stella_nn::StellaTinyNNModel*>(tiny_nn_handle);
    thread_local stella_nn::TinyForwardScratch sc;
    model->predict_state_value_batch(
        B, pure_rows, pure_offsets,
        cond_state, in_cs_dim,
        out_v_state, out_state_probs, sc
    );

#if defined(_OPENMP)
    if (num_threads > 0) omp_set_num_threads(prev_threads);
#endif
    return 0;
}

STELLA_SIM_API int32_t stella_sim_rollout_to_end_tiny_fused(
    void* sim_handle,
    const void* tiny_nn_handle,
    int32_t max_steps,
    double deadline_ms,
    int32_t num_threads,
    int32_t return_leaf_val,
    uint8_t* out_done_mask,
    TerminalEvalC* out_evals,
    float* out_leaf_v_state,
    float* out_leaf_state_probs,
    RolloutSummaryC* out_summary
) {
    if (sim_handle == nullptr || tiny_nn_handle == nullptr) return -1;
    auto* bh = static_cast<BatchHandle*>(sim_handle);
    const auto* model = static_cast<const stella_nn::StellaTinyNNModel*>(tiny_nn_handle);
    const BatchConfig& cfg = *bh->cfg;
    const int32_t B = static_cast<int32_t>(bh->envs.size());

    if (B == 0) {
        if (out_summary != nullptr) {
            std::memset(out_summary, 0, sizeof(RolloutSummaryC));
        }
        return 0;
    }

    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    if (out_evals != nullptr) {
        std::memset(out_evals, 0, static_cast<size_t>(B) * sizeof(TerminalEvalC));
    }
    if (out_leaf_v_state != nullptr) {
        for (int32_t i = 0; i < B; ++i) out_leaf_v_state[i] = nan_f;
    }
    if (out_leaf_state_probs != nullptr) {
        for (int32_t i = 0; i < B * 3; ++i) out_leaf_state_probs[i] = nan_f;
    }

    std::vector<uint8_t> done_local;
    uint8_t* done_ptr = out_done_mask;
    if (done_ptr == nullptr) {
        done_local.assign(static_cast<size_t>(B), 0);
        done_ptr = done_local.data();
    }
    std::vector<double> vals(static_cast<size_t>(B), 0.0);
    std::vector<float> gprobs(static_cast<size_t>(B), 0.0f);

    auto is_done_fn = [&](int i) -> bool {
        const SimEnv& env = bh->envs[static_cast<size_t>(i)];
        return env.phase == PHASE_END || env.runtime_error != 0;
    };
    auto act_count_fn = [&](int i) -> int {
        return bh->envs[static_cast<size_t>(i)].act_count;
    };
    auto pure_count_fn = [&](int i) -> int {
        int pc = bh->envs[static_cast<size_t>(i)].pure_act_count;
        return pc > 0 ? pc : 1;
    };
    auto encode_one_fn = [&](int i, float* cs172, float* ca_rows, float* p_rows, int64_t* j2p) {
        const SimEnv& env = bh->envs[static_cast<size_t>(i)];
        encode_pure_env(env, p_rows);
        encode_joint_env(env, cfg, cs172, ca_rows);
        for (int j = 0; j < env.act_count; ++j) {
            j2p[j] = static_cast<int64_t>(env.joint_to_pure[j]);
        }
    };
    auto step_one_fn = [&](int i, int chosen_idx) -> bool {
        SimEnv& env = bh->envs[static_cast<size_t>(i)];
        if (env.phase == PHASE_END || env.runtime_error != 0) return true;
        if (!step_env_single(env, cfg, chosen_idx)) return true;
        return env.phase == PHASE_END || env.runtime_error != 0;
    };
    auto eval_term_fn = [&](int i, double& out_r, float& out_g, int32_t& out_m6, int32_t& out_c1) {
        TerminalEvalC te;
        eval_terminal_env(bh->envs[static_cast<size_t>(i)], cfg, te);
        if (out_evals != nullptr) out_evals[i] = te;
        out_r = te.tiered_reward;
        out_g = te.mod_graduated ? 1.0f : 0.0f;
        out_m6 = te.mod_all_must6;
        out_c1 = te.mod_all_concerto_lv1;
    };

    stella_nn::RolloutSummaryC sm = stella_nn::rollout_to_end_tiny_fused(
        B, *model, max_steps, deadline_ms, num_threads, return_leaf_val != 0,
        vals.data(), gprobs.data(), done_ptr,
        is_done_fn, act_count_fn, pure_count_fn, encode_one_fn, step_one_fn, eval_term_fn,
        out_leaf_state_probs
    );

    for (int32_t i = 0; i < B; ++i) {
        if (bh->envs[static_cast<size_t>(i)].runtime_error != 0) {
            return -2;
        }
    }

    if (return_leaf_val != 0 && model->cfg.has_aux_head != 0 && out_leaf_v_state != nullptr) {
        for (int32_t i = 0; i < B; ++i) {
            if (done_ptr[i] == 0) {
                out_leaf_v_state[i] = static_cast<float>(vals[static_cast<size_t>(i)]);
            }
        }
    }

    if (out_summary != nullptr) {
        out_summary->steps_executed = sm.steps_executed;
        out_summary->nn_forwards = sm.nn_forwards;
        out_summary->trivial_steps = sm.trivial_steps;
        out_summary->timed_out = sm.timed_out;
        out_summary->completed_envs = sm.completed_envs;
        out_summary->elapsed_ms = sm.elapsed_ms;
    }
    return 0;
}
