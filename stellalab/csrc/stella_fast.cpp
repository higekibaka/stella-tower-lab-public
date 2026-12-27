// Zero-dependency C++17 accelerator for Stella Tower Lab (MSVC & GCC/Clang compatible).
// Faithfully reproduces:
//   1. modifiers.py: optimize_potentials_with_brew
//   2. modifiers.py: optimize_notes_with_melody (including >99 overflow subset search)
//   3. features_joint.py: encode_joint_menu cond_state[160] + cond_actions[A, 80]
//   4. env.py / integrated_r3/stella/features.py: encode_pure_actions_flex [P, 958]

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(_WIN32)
#define STELLA_API extern "C" __declspec(dllexport)
#else
#define STELLA_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr int STELLA_ABI_VER = 1;
constexpr int MAX_POT_LV = 6;
constexpr int MIN_ACQ_LV = 1;
constexpr int MAX_MOD_NOTE = 99;
constexpr int NUM_NOTES = 13;
constexpr int COND_STATE_DIM = 160;
constexpr int COND_ACTION_DIM = 80;
constexpr int PURE_STATE_DIM = 809;
constexpr int PURE_FEATURE_DIM = 958;

// stella_sim.py constants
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

constexpr float AFFORD_THRESHOLDS[16] = {
    40.0f, 60.0f, 100.0f, 120.0f, 160.0f, 180.0f, 200.0f, 260.0f,
    340.0f, 540.0f, 740.0f, 360.0f, 620.0f, 960.0f, 1500.0f, 2240.0f
};

// Sorted OPTIONS[87] matching integrated_r3/stella/features.py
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

inline double clamp_d(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// ============================================================================
// 1. Potential Brew Optimizer (exact port of optimize_potentials_with_brew)
// ============================================================================

inline double step_marginal_value(
    int target,
    uint8_t must_max6,
    double priority_weight,
    int level_after_inc,
    double w_must6,
    double w_secondary,
    double w_extra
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
                total += step_marginal_value(
                    target[i], must_max6[i], pw, k, w_must6, w_secondary, w_extra
                );
            }
            if (must_max6[i] && lv >= MAX_POT_LV) {
                ++maxed_m6;
            }
        }
        if (m6_total > 0 && maxed_m6 == m6_total) {
            total += all_must6_bonus;
        }
        return total;
    };

    auto greedy_transfer = [&](int32_t* lvls, int rem_budget, const uint8_t* locked) {
        int moved = 0;
        while (moved < rem_budget) {
            double best_gain = 1e-12;
            int best_d = -1;
            int best_r = -1;
            for (int r_idx = 0; r_idx < n; ++r_idx) {
                if (lvls[r_idx] < MIN_ACQ_LV || lvls[r_idx] >= MAX_POT_LV) continue;
                double gain_r = step_marginal_value(
                    target[r_idx], must_max6[r_idx], get_pw(r_idx), lvls[r_idx] + 1,
                    w_must6, w_secondary, w_extra
                );
                for (int d_idx = 0; d_idx < n; ++d_idx) {
                    if (d_idx == r_idx || (locked && locked[d_idx])) continue;
                    if (lvls[d_idx] <= MIN_ACQ_LV) continue;
                    double loss_d = step_marginal_value(
                        target[d_idx], must_max6[d_idx], get_pw(d_idx), lvls[d_idx],
                        w_must6, w_secondary, w_extra
                    );
                    double net = gain_r - loss_d;
                    if (net > best_gain) {
                        best_gain = net;
                        best_d = d_idx;
                        best_r = r_idx;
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
                if (actual[idx] < MAX_POT_LV) {
                    total_deficit += (MAX_POT_LV - actual[idx]);
                }
            }
            if (total_deficit >= 0 && total_deficit <= budget) {
                struct DonorStep {
                    double loss;
                    int idx;
                };
                DonorStep donors[384];
                int donor_cnt = 0;
                for (int d_idx = 0; d_idx < n; ++d_idx) {
                    if (is_m6_locked[d_idx] || actual[d_idx] <= MIN_ACQ_LV) continue;
                    double pw = get_pw(d_idx);
                    for (int lv = actual[d_idx]; lv > MIN_ACQ_LV; --lv) {
                        double loss = step_marginal_value(
                            target[d_idx], must_max6[d_idx], pw, lv,
                            w_must6, w_secondary, w_extra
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
                    for (int k = 0; k < total_deficit; ++k) {
                        cand2[donors[k].idx] -= 1;
                    }
                    for (int k = 0; k < m6_total; ++k) {
                        int idx = must6_indices[k];
                        if (actual[idx] < MAX_POT_LV) {
                            cand2[idx] += (MAX_POT_LV - actual[idx]);
                        }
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

// ============================================================================
// 2. Note Melody Optimizer (exact port of optimize_notes_with_melody)
// ============================================================================

struct ConcertoTables {
    int g_count;
    const int32_t* group_tier_offsets;
    const int32_t* tier_req_offsets;
    const int32_t* req_note_idx;
    const int32_t* req_cnt;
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
            if (ok) {
                lv = (t - t_begin) + 1;
            } else {
                break;
            }
        }
        out_lvs[g] = lv;
    }
}

struct OvDim {
    int min_take;
    int max_take;
    int dim;
};

struct PairInt {
    int val;
    int dim;
};

bool min_transfer_for_floors(
    const int32_t* orig,
    const int32_t* floors,
    int budget,
    int& out_moved,
    int32_t* out_mod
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
            if (ok_cap && need <= budget) {
                reach = (t - t_begin) + 1;
            } else {
                break;
            }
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
// 3. EVENT_DATA outcomes for pure_rows (exact rational fractions)
// ============================================================================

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

inline void write_card(float* dst, const int32_t* card) {
    // card: [is_new, role, quality, target, old_lv, new_lv, index]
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

// ============================================================================
// 4. Internal Pure Action Encoder (exact port of encode_pure_actions_flex)
// ============================================================================

void encode_pure_actions_impl(
    int h_count,
    const int32_t* h_rows,          // [h_count * 5]
    const int32_t* pool_offsets,    // [7]
    const int32_t* pool_targets,    // [pool_offsets[6]]
    int ebel_count,
    const int32_t* ebel_gf,         // [ebel_count * 2]
    const float* ebel_prob,         // [ebel_count]
    int cbel_count,
    const int32_t* cbel_gf,         // [cbel_count * 2]
    const float* cbel_prob,         // [cbel_count]
    // core scalars:
    // [0]=phase_id, [1]=node, [2]=floor, [3]=shopOrdinal, [4]=shopReturnPhase_id,
    // [5]=coins, [6]=freeEnhance, [7]=paidIndex, [8]=restocks, [9]=firstInitial,
    // [10]=P, [11]=Q, [12]=h, [13]=cap, [14]=k, [15]=eventId,
    // [16]=has_source, [17]=src_rarity, [18]=src_roleMode, [19]=src_boundRole,
    // [20]=src_returnPhase, [21]=src_rerollAllowed
    const int32_t* scalars,
    const int32_t* stock,           // [6]
    int offer_count,
    const int32_t* offer_rows,      // [offer_count * 7]
    int seen_count,
    const int32_t* seen_events,     // [seen_count]
    int ev_opt_count,
    const int32_t* ev_options,      // [ev_opt_count]
    int pure_act_count,
    // pure_act_rows: [pure_act_count * 4]: kind_id (0..13 matching KINDS), index, price, type
    const int32_t* pure_act_rows,
    float* out_rows                 // [pure_act_count * 958]
) {
    if (pure_act_count <= 0) return;

    float base[PURE_STATE_DIM];
    std::memset(base, 0, sizeof(base));

    int h_hist[6][7];
    int p_hist[6][7];
    int h_sum[6][5];
    std::memset(h_hist, 0, sizeof(h_hist));
    std::memset(p_hist, 0, sizeof(p_hist));
    std::memset(h_sum, 0, sizeof(h_sum));

    int current_score = 0;
    for (int r = 0; r < h_count; ++r) {
        int role = h_rows[r * 5 + 0];
        int quality = h_rows[r * 5 + 1];
        int target = h_rows[r * 5 + 2];
        int level = h_rows[r * 5 + 3];
        int count = h_rows[r * 5 + 4];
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

    // ordered_pools [252:324] & p_summary
    float p_summary[6][3];
    for (int i = 0; i < 6; ++i) {
        int p_begin = pool_offsets[i];
        int p_end = pool_offsets[i + 1];
        int cnt = p_end - p_begin;
        int subtotal = 0;
        int off = POOL_OFFSETS[i];
        for (int j = 0; j < cnt; ++j) {
            int t = pool_targets[p_begin + j];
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

    // original_histogram [324:366]
    for (int i = 0; i < 6; ++i) {
        for (int t = 0; t < 7; ++t) {
            base[324 + i * 7 + t] = static_cast<float>(static_cast<double>(h_hist[i][t] + p_hist[i][t]) / 9.0);
        }
    }

    // event_posterior [366:390]
    for (int k = 0; k < ebel_count; ++k) {
        int g = ebel_gf[k * 2 + 0];
        int f = ebel_gf[k * 2 + 1];
        base[366 + g * 4 + f] = ebel_prob[k];
    }

    // coin_posterior [390:438] (even slots only)
    for (int k = 0; k < cbel_count; ++k) {
        int g = cbel_gf[k * 2 + 0];
        int f = cbel_gf[k * 2 + 1];
        base[390 + (g * 4 + f) * 2] = cbel_prob[k];
    }

    int phase_id = scalars[0];
    int node = scalars[1];
    int floor = scalars[2];
    int shop_ord = scalars[3];
    int ret_phase_id = scalars[4];
    int coins = scalars[5];
    int free_enh = scalars[6];
    int paid_idx = scalars[7];
    int restocks = scalars[8];
    int first_init = scalars[9];
    int p_flag = scalars[10];
    int q_flag = scalars[11];
    int h_cnt = scalars[12];
    int cap = scalars[13];
    int k_ev = scalars[14];
    int event_id = scalars[15];

    // phase [438:448]
    if (phase_id >= 0 && phase_id < 10) base[438 + phase_id] = 1.0f;

    // position [448:453]
    base[448] = static_cast<float>(static_cast<double>(node) / 46.0);
    base[449] = static_cast<float>(static_cast<double>(floor) / 20.0);
    base[450] = static_cast<float>(static_cast<double>(shop_ord) / 4.0);
    base[451] = static_cast<float>(static_cast<double>(46 - node) / 46.0);
    base[452] = static_cast<float>(static_cast<double>(20 - floor) / 20.0);

    // return_phase [453:456]
    if (ret_phase_id >= 0 && ret_phase_id < 3) base[453 + ret_phase_id] = 1.0f;

    // wallet [456:469]
    double abs_coins = std::fabs(static_cast<double>(coins));
    double log_w = std::copysign(std::log1p(abs_coins), static_cast<double>(coins)) / 10.0;
    base[456] = static_cast<float>(static_cast<double>(coins) / 2000.0);
    base[457] = static_cast<float>(log_w);
    base[458] = static_cast<float>(free_enh);
    base[459] = static_cast<float>(static_cast<double>(paid_idx) / 6.0);
    for (int s = 0; s < 6; ++s) {
        base[460 + s] = static_cast<float>(static_cast<double>(stock[s]) / 8.0);
    }
    base[466] = static_cast<float>(static_cast<double>(restocks) / 2.0);
    base[467] = static_cast<float>(first_init);
    int pi_clamped = paid_idx < 0 ? 0 : (paid_idx > 6 ? 6 : paid_idx);
    base[468] = static_cast<float>(static_cast<double>(PRICES[pi_clamped]) / 740.0);

    // new_history [469:472]
    base[469] = static_cast<float>(p_flag);
    base[470] = static_cast<float>(q_flag);
    base[471] = static_cast<float>(static_cast<double>(h_cnt) / 10.0);

    // offers [472:565]
    int oc = offer_count < 3 ? offer_count : 3;
    for (int i = 0; i < oc; ++i) {
        write_card(base + 472 + i * 31, offer_rows + i * 7);
    }

    // source [565:580]
    if (scalars[16]) {
        base[565] = 1.0f;
        base[566 + scalars[17]] = 1.0f;
        base[569 + scalars[18]] = 1.0f;
        base[572 + scalars[19]] = 1.0f;
        base[576 + scalars[20]] = 1.0f;
        base[579] = static_cast<float>(scalars[21]);
    }

    // seen_events [580:608]
    for (int i = 0; i < seen_count; ++i) {
        int ev = seen_events[i];
        if (ev >= 101 && ev <= 128) base[580 + (ev - 101)] = 1.0f;
    }

    // event_id [608:637]
    if (event_id == 0) {
        base[608] = 1.0f;
    } else if (event_id >= 101 && event_id <= 128) {
        base[609 + (event_id - 101)] = 1.0f;
    }

    // event_options [637:724]
    for (int i = 0; i < ev_opt_count; ++i) {
        int idx = find_option_index(ev_options[i]);
        if (idx >= 0) base[637 + idx] = 1.0f;
    }

    // event_history [724:726]
    base[724] = static_cast<float>(static_cast<double>(k_ev) / 4.0);
    base[725] = 0.0f;

    // objective [726:729]
    base[726] = static_cast<float>(static_cast<double>(cap) / 144.0);
    base[727] = static_cast<float>(static_cast<double>(current_score) / 144.0);
    base[728] = static_cast<float>(static_cast<double>(cap - current_score) / 144.0);

    // inventory_summary [729:777] (6 x 8)
    constexpr double H_SCALE[5] = {9.0, 54.0, 54.0, 54.0, 9.0};
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 5; ++j) {
            base[729 + i * 8 + j] = static_cast<float>(static_cast<double>(h_sum[i][j]) / H_SCALE[j]);
        }
        for (int j = 0; j < 3; ++j) {
            base[729 + i * 8 + 5 + j] = p_summary[i][j];
        }
    }

    // affordability [777:809] (16 x 2)
    for (int i = 0; i < 16; ++i) {
        double thr = static_cast<double>(AFFORD_THRESHOLDS[i]);
        base[777 + i * 2 + 0] = (static_cast<double>(coins) >= thr) ? 1.0f : 0.0f;
        base[777 + i * 2 + 1] = static_cast<float>(clamp_d((static_cast<double>(coins) - thr) / 500.0, -3.0, 3.0));
    }

    // Compute heuristic_action preferred_idx & common_prior (exact port of environment.py)
    int preferred_idx = 0;
    if (phase_id == 5 || phase_id == 6) {  // PAGE or ENHANCE_PAGE
        bool found = false;
        int best_k0 = 0, best_k1 = 0, best_k2 = 0, best_k3 = 0;
        for (int i = 0; i < pure_act_count; ++i) {
            if (pure_act_rows[i * 4 + 0] != 0) continue;  // SELECT = 0
            int a_index = pure_act_rows[i * 4 + 1];
            const int32_t* c = offer_rows + (a_index - 1) * 7;
            int is_new = c[0], target = c[3], old_lv = c[4], level = c[5];
            int k0 = (target < level ? target : level) - (target < old_lv ? target : old_lv);
            int k1 = target > 0 ? 1 : 0;
            int k2 = (target > level ? (target - level) : 0) * (is_new ? 1 : 0);
            int k3 = -a_index;
            if (!found ||
                k0 > best_k0 ||
                (k0 == best_k0 && (k1 > best_k1 ||
                (k1 == best_k1 && (k2 > best_k2 ||
                (k2 == best_k2 && k3 > best_k3)))))) {
                found = true;
                best_k0 = k0; best_k1 = k1; best_k2 = k2; best_k3 = k3;
                preferred_idx = i;
            }
        }
    } else if (phase_id == 8) {  // SHOP
        int free_enh_idx = -1;
        int first_enh_idx = -1;
        int best_buy_idx = -1;
        int best_buy_price = 1 << 30;
        int best_buy_type = 1 << 30;
        int leave_idx = -1;
        for (int i = 0; i < pure_act_count; ++i) {
            int kind = pure_act_rows[i * 4 + 0];
            int price = pure_act_rows[i * 4 + 2];
            int atype = pure_act_rows[i * 4 + 3];
            if (kind == 2) {  // ENHANCE
                if (first_enh_idx < 0) first_enh_idx = i;
                if (price == 0 && free_enh_idx < 0) free_enh_idx = i;
            } else if (kind == 3) {  // BUY
                if (best_buy_idx < 0 || price < best_buy_price || (price == best_buy_price && atype < best_buy_type)) {
                    best_buy_idx = i;
                    best_buy_price = price;
                    best_buy_type = atype;
                }
            } else if (kind == 5) {  // LEAVE
                if (leave_idx < 0) leave_idx = i;
            }
        }
        if (free_enh_idx >= 0) preferred_idx = free_enh_idx;
        else if (best_buy_idx >= 0) preferred_idx = best_buy_idx;
        else if (first_enh_idx >= 0) preferred_idx = first_enh_idx;
        else if (leave_idx >= 0) preferred_idx = leave_idx;
    } else if (phase_id == 7) {  // EVENT
        double best_u = -1e18;
        for (int i = 0; i < pure_act_count; ++i) {
            int kind = pure_act_rows[i * 4 + 0];
            double u = 0.0;
            if (kind == 6) {  // EVENT_OPTION
                int oid = pure_act_rows[i * 4 + 1];
                EventOutcome ocs[4];
                int n_oc = get_event_outcomes(oid, ocs);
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

    int rem_cap = cap > current_score ? (cap - current_score) : 0;
    double rem_minus_half = (static_cast<double>(rem_cap) - 0.5) > 0.0 ? (static_cast<double>(rem_cap) - 0.5) : 0.0;
    double floor_coin_est = 3.1 * static_cast<double>(20 - floor) + static_cast<double>(coins) / 180.0;
    double common_prior = rem_minus_half < floor_coin_est ? rem_minus_half : floor_coin_est;

    for (int i = 0; i < pure_act_count; ++i) {
        float* row = out_rows + i * PURE_FEATURE_DIM;
        std::memcpy(row, base, PURE_STATE_DIM * sizeof(float));
        std::memset(row + PURE_STATE_DIM, 0, (PURE_FEATURE_DIM - PURE_STATE_DIM) * sizeof(float));

        int kind = pure_act_rows[i * 4 + 0];
        int a_idx = pure_act_rows[i * 4 + 1];
        int price = pure_act_rows[i * 4 + 2];
        int atype = pure_act_rows[i * 4 + 3];

        // action_kind [809:823]
        if (kind >= 0 && kind < 14) row[809 + kind] = 1.0f;

        double immediate = 0.0;
        if (kind == 0 && a_idx >= 1 && a_idx <= oc) {  // SELECT
            const int32_t* card = offer_rows + (a_idx - 1) * 7;
            write_card(row + 829, card);
            int target = card[3], old_lv = card[4], new_lv = card[5];
            immediate = static_cast<double>((target < new_lv ? target : new_lv) - (target < old_lv ? target : old_lv));
        }

        // action_numbers [823:829]
        row[823] = static_cast<float>(static_cast<double>(price) / 740.0);
        row[824] = static_cast<float>(static_cast<double>(coins - price) / 2000.0);
        row[825] = (kind == 0 || kind == 3) ? static_cast<float>(static_cast<double>(a_idx) / 9.0) : 0.0f;
        row[826] = (kind == 3) ? static_cast<float>(static_cast<double>(atype) / 2.0) : 0.0f;
        row[827] = (price == 0) ? 1.0f : 0.0f;
        row[828] = static_cast<float>(immediate / 6.0);

        // action_option [860:947] & event_expectation [947:957]
        if (kind == 6 || kind == 7) {  // EVENT_OPTION or SKIP_EVENT
            int oid = (kind == 6) ? a_idx : 0;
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

        // heuristic_q_prior [957]
        row[957] = static_cast<float>((common_prior + (i == preferred_idx ? 0.25 : 0.0)) / 20.0);
    }
}

// ============================================================================
// 5. Internal Joint Feature Encoder (exact port of features_joint.py 160/80)
// ============================================================================

void encode_joint_features_impl(
    int h_count,
    const int32_t* h_rows,          // [h_count * 5]
    const int32_t* pool_offsets,    // [7]
    const int32_t* pool_targets,    // [pool_offsets[6]]
    const int32_t* notes,           // [13]
    const uint8_t* drop_mask,       // [13]
    const ConcertoTables& tbl,
    // scalars (same layout as pure encoder):
    // [0]=phase_id, [1]=node, [2]=floor, [3]=shopOrdinal, [4]=shopReturnPhase_id,
    // [5]=coins, [6]=freeEnhance, [7]=paidIndex, [8]=restocks, [9]=firstInitial,
    // [10]=P, [11]=Q, [12]=h, [13]=cap, [14]=k, [15]=eventId,
    // [16]=has_source, [17]=src_rarity, [18]=src_roleMode, [19]=src_boundRole,
    // [20]=src_returnPhase, [21]=src_rerollAllowed
    const int32_t* scalars,
    const int32_t* stock,           // [6]
    int pot_budget,
    int note_budget,
    int offer_count,
    const int32_t* offer_rows,      // [offer_count * 7]
    int goods_count,
    // goods_rows: [goods_count * 6]: sid, is_note, note_id, quantity, price, base_price
    const int32_t* goods_rows,
    int action_count,
    // action_rows: [action_count * 4]: kind_id (0..8 matching ACTION_KIND_LIST), index, price, type
    const int32_t* action_rows,
    const int32_t* joint_to_pure,   // [action_count]
    float* out_cond_state,          // [160]
    float* out_cond_actions         // [action_count * 80]
) {
    std::memset(out_cond_state, 0, COND_STATE_DIM * sizeof(float));
    if (action_count > 0) {
        std::memset(out_cond_actions, 0, static_cast<size_t>(action_count) * COND_ACTION_DIM * sizeof(float));
    }

    // --- 0. Condition flags [0:4] ---
    double p_norm = clamp_d(static_cast<double>(pot_budget), 0.0, 5.0) / 5.0;
    double n_norm = clamp_d(static_cast<double>(note_budget), 0.0, 15.0) / 15.0;
    out_cond_state[0] = static_cast<float>(p_norm);
    out_cond_state[1] = static_cast<float>(n_norm);
    out_cond_state[2] = pot_budget > 0 ? 1.0f : 0.0f;
    out_cond_state[3] = note_budget > 0 ? 1.0f : 0.0f;

    // --- 1. Potential Brew Summary [4:24] ---
    int32_t it_role[64];
    int32_t it_target[64];
    int32_t it_actual[64];
    uint8_t it_m6[64];
    int n_items = 0;

    int eff_score_h = 0;
    for (int r = 0; r < h_count; ++r) {
        int role = h_rows[r * 5 + 0];
        int target = h_rows[r * 5 + 2];
        int actual = h_rows[r * 5 + 3];
        int count = h_rows[r * 5 + 4];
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
        for (int k = pool_offsets[pi]; k < pool_offsets[pi + 1] && n_items < 64; ++k) {
            int t = pool_targets[k];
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

    for (int i = 0; i < n_items; ++i) {
        int t = it_target[i];
        int a = it_actual[i];
        int r = it_role[i] - 1;
        if (a >= 1) role_learned[r] += 1;
        if (a >= MAX_POT_LV) role_maxed[r] += 1;
        if (it_m6[i]) {
            ++m6_total;
            if (a == 0) {
                ++m6_unacq;
                role_m6_unacq[r] += 1;
            } else if (a >= MAX_POT_LV) {
                ++m6_maxed_raw;
            } else {
                m6_unlocked_def += (MAX_POT_LV - a);
            }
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
    brew_core(n_items, it_target, it_actual, it_m6, nullptr, pot_budget, 10.0, 1.5, 0.05, 40.0, brew_res);

    int m6_def_after = 0;
    int m6_unlocked_def_after = 0;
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

    // --- 2. Note + Concerto Summary [24:116] (92 dims) ---
    MelodyResult cur_mel;
    melody_core(notes, tbl, note_budget, nullptr, 100.0, 10.0, cur_mel);

    float lv1_req[NUM_NOTES];
    float demand_freq[NUM_NOTES];
    std::memset(lv1_req, 0, sizeof(lv1_req));
    std::memset(demand_freq, 0, sizeof(demand_freq));
    for (int g = 0; g < tbl.g_count; ++g) {
        int t_begin = tbl.group_tier_offsets[g];
        int t_end = tbl.group_tier_offsets[g + 1];
        if (t_begin >= t_end) continue;
        for (int r = tbl.tier_req_offsets[t_begin]; r < tbl.tier_req_offsets[t_begin + 1]; ++r) {
            int ni = tbl.req_note_idx[r];
            float cnt = static_cast<float>(tbl.req_cnt[r]);
            if (cnt > lv1_req[ni]) lv1_req[ni] = cnt;
            demand_freq[ni] += 1.0f;
        }
    }

    float lv1_def[NUM_NOTES];
    float lv1_surp[NUM_NOTES];
    double total_lv1_def = 0.0, total_lv1_surp = 0.0, total_notes = 0.0;
    double req_sum = 0.0, nonreq_sum = 0.0;
    for (int j = 0; j < NUM_NOTES; ++j) {
        float nj = static_cast<float>(notes[j]);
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
        out_cond_state[24 + 4 * 13 + j] = drop_mask[j] ? 1.0f : 0.0f;
    }

    // conc_feats [89:107] (6 x 3)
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

    // global_note_feats [107:116] (9 dims)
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

    // --- 3. Misc [116:148] (32 dims) ---
    int phase_id = scalars[0];
    int node = scalars[1];
    int floor = scalars[2];
    int shop_ord = scalars[3];
    int coins = scalars[5];
    int free_enh = scalars[6];
    int paid_idx = scalars[7];
    int restocks = scalars[8];
    int cap = scalars[13];
    int has_source = scalars[16];
    int src_rarity = scalars[17];
    int src_role_mode = scalars[18];
    int src_ret_phase = scalars[20];

    float* misc = out_cond_state + 116;
    misc[0] = static_cast<float>(floor / 20.0);
    misc[1] = static_cast<float>(node / 46.0);
    misc[2] = static_cast<float>((20 - floor) / 20.0);
    misc[3] = static_cast<float>(shop_ord / 4.0);
    misc[4] = static_cast<float>(clamp_d(coins / 2000.0, -1.0, 4.0));
    misc[5] = static_cast<float>(free_enh);
    misc[6] = static_cast<float>(restocks / 2.0);
    misc[7] = (phase_id == 5) ? 1.0f : 0.0f;   // PAGE
    misc[8] = (phase_id == 6) ? 1.0f : 0.0f;   // ENHANCE_PAGE
    misc[9] = (phase_id == 8) ? 1.0f : 0.0f;   // SHOP
    misc[10] = (phase_id == 7) ? 1.0f : 0.0f;  // EVENT
    misc[11] = (floor >= 19) ? 1.0f : 0.0f;

    int note_goods_cnt = 0;
    int drink_goods_cnt = 0;
    int helpful_cnt = 0;
    int min_helpful_price = 9999;
    float m20 = 0.0f, m21 = 0.0f;
    for (int gi = 0; gi < goods_count; ++gi) {
        int is_note = goods_rows[gi * 6 + 1];
        if (is_note) {
            ++note_goods_cnt;
            int nid = goods_rows[gi * 6 + 2];
            int qty = goods_rows[gi * 6 + 3];
            int gprice = goods_rows[gi * 6 + 4];
            int ni = nid - 90011;
            if (ni >= 0 && ni < NUM_NOTES && lv1_def[ni] > 0.0f) {
                ++helpful_cnt;
                if (gprice < min_helpful_price) min_helpful_price = gprice;
                if (coins >= gprice) {
                    float q_eff = static_cast<float>(qty) < lv1_def[ni] ? static_cast<float>(qty) : lv1_def[ni];
                    m20 += q_eff / 20.0f;
                    m21 += (qty >= 15 ? 1.0f : 0.0f) / 2.0f;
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
    double cap_denom = cap > 1 ? static_cast<double>(cap) : 1.0;
    misc[23] = static_cast<float>(static_cast<double>(cap - eff_score_h) / cap_denom);
    misc[24] = static_cast<float>(req_sum / 150.0);
    misc[25] = static_cast<float>(nonreq_sum / 100.0);
    double tot_rn = req_sum + nonreq_sum;
    misc[26] = static_cast<float>(nonreq_sum / (tot_rn > 1.0 ? tot_rn : 1.0));
    misc[27] = (coins >= 400) ? 1.0f : 0.0f;
    misc[28] = (coins >= 200) ? 1.0f : 0.0f;
    misc[29] = (coins >= 100) ? 1.0f : 0.0f;
    misc[30] = (m6_unacq == 0 && m6_unlocked_def <= pot_budget) ? 1.0f : 0.0f;
    misc[31] = cur_mel.all_lv1_after ? 1.0f : 0.0f;

    // --- 4. v2 Shop Economy [148:160] (12 dims) ---
    bool in_shop_or_page = (phase_id == 8) || ((phase_id == 5 || phase_id == 6) && has_source && src_ret_phase == 1);
    int start_idx = node - 1;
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

    double shop_enhance_reserve = 0.0;
    double shop_drink_reserve = 0.0;
    if (in_shop_or_page) {
        int pi = paid_idx < 0 ? 0 : (paid_idx > 3 ? 3 : paid_idx);
        for (int k = pi; k < 3; ++k) shop_enhance_reserve += static_cast<double>(PRICES[k]);
        double dr = 0.0;
        for (int j = 0; j < 3; ++j) dr += static_cast<double>(DRINK_PRICES[j]) * static_cast<double>(stock[3 + j]);
        if (stock[0] > 0) dr += 100.0;
        shop_drink_reserve = dr < 500.0 ? dr : 500.0;
    } else if (shops_remaining > 0) {
        shop_enhance_reserve = 360.0;
        shop_drink_reserve = 300.0;
    }

    double note_reserve = (!cur_mel.all_lv1_after && shops_remaining > 0) ? 144.0 : 0.0;
    double safe_reserve = shop_enhance_reserve + shop_drink_reserve + note_reserve;
    double projected_shop_coins = static_cast<double>(coins) + battle_coins_before_next_shop;

    float page_is_ordinary_pool = (phase_id == 5 && (!has_source || src_role_mode == 0)) ? 1.0f : 0.0f;
    float page_is_targeted_pool = (phase_id == 5 && has_source && (src_role_mode == 1 || src_role_mode == 2)) ? 1.0f : 0.0f;
    float page_is_rare_pool = (phase_id == 5 && has_source && src_rarity == 2) ? 1.0f : 0.0f;

    out_cond_state[148] = in_shop_or_page ? 1.0f : 0.0f;
    out_cond_state[149] = static_cast<float>(shops_remaining / 4.0);
    out_cond_state[150] = (floor >= 13 && shops_remaining > 0) ? 1.0f : 0.0f;
    out_cond_state[151] = static_cast<float>(battle_coins_before_next_shop / 1000.0);
    out_cond_state[152] = static_cast<float>(clamp_d(projected_shop_coins / 2000.0, -1.0, 4.0));
    out_cond_state[153] = static_cast<float>(shop_enhance_reserve / 500.0);
    out_cond_state[154] = static_cast<float>(shop_drink_reserve / 500.0);
    out_cond_state[155] = static_cast<float>(safe_reserve / 1000.0);
    out_cond_state[156] = static_cast<float>(clamp_d((projected_shop_coins - safe_reserve) / 1000.0, -1.0, 2.0));
    out_cond_state[157] = page_is_ordinary_pool;
    out_cond_state[158] = page_is_targeted_pool;
    out_cond_state[159] = page_is_rare_pool;

    // --- 5. Action Features [A, 80] ---
    bool offer_has_useful = false;
    if (offer_count > 0) {
        bool need_bb = (pot_budget > 0 && m6_unlocked_def > meta_waste_bb);
        for (int oi = 0; oi < offer_count; ++oi) {
            int target = offer_rows[oi * 7 + 3];
            int old_lv = offer_rows[oi * 7 + 4];
            int new_lv = offer_rows[oi * 7 + 5];
            if (target == MAX_POT_LV && old_lv < MAX_POT_LV) {
                offer_has_useful = true;
                break;
            }
            int eff_gain = (target < new_lv ? target : new_lv) - (target < old_lv ? target : old_lv);
            if (target > 0 && target < MAX_POT_LV && eff_gain > 0 && (target >= 4 || eff_gain >= 2)) {
                offer_has_useful = true;
                break;
            }
            if (need_bb) {
                bool is_waste = (target == 0);
                int old_bb = is_waste ? (old_lv > 1 ? old_lv - 1 : 0) : (old_lv > target ? old_lv - target : 0);
                int new_bb = is_waste ? (new_lv > 1 ? new_lv - 1 : 0) : (new_lv > target ? new_lv - target : 0);
                if (new_bb > old_bb) {
                    offer_has_useful = true;
                    break;
                }
            }
        }
    }

    int rem_pool_role[3];
    for (int r = 0; r < 3; ++r) {
        rem_pool_role[r] = (pool_offsets[2 * r + 1] - pool_offsets[2 * r])
                         + (pool_offsets[2 * r + 2] - pool_offsets[2 * r + 1]);
    }

    int32_t n_after[NUM_NOTES];
    MelodyResult mel_after;

    for (int i = 0; i < action_count; ++i) {
        float* row = out_cond_actions + i * COND_ACTION_DIM;
        int kind = action_rows[i * 4 + 0];   // 0=SELECT,1=REROLL,2=BUY,3=BUY_NOTE,4=ENHANCE,5=RESTOCK,6=LEAVE,7=EVENT_OPTION,8=SKIP_EVENT
        int a_idx = action_rows[i * 4 + 1];
        int price = action_rows[i * 4 + 2];
        int atype = action_rows[i * 4 + 3];

        if (kind >= 0 && kind < 9) row[kind] = 1.0f;
        row[9]  = (joint_to_pure[i] >= 0) ? 1.0f : 0.0f;
        row[10] = static_cast<float>(price / 500.0);
        row[11] = static_cast<float>((coins - price) / 2000.0);
        row[12] = (price == 0) ? 1.0f : 0.0f;
        row[13] = static_cast<float>(p_norm);
        row[14] = static_cast<float>(n_norm);

        if (kind == 0 && a_idx >= 1 && a_idx <= offer_count) {  // SELECT
            const int32_t* c = offer_rows + (a_idx - 1) * 7;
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

            // [76:80] RSI 8/7/7 fatal slot lockout warning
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
        } else if (kind == 3) {  // BUY_NOTE
            int target_sid = a_idx - 1;
            int found_gi = -1;
            for (int gi = 0; gi < goods_count; ++gi) {
                if (goods_rows[gi * 6 + 0] == target_sid) {
                    found_gi = gi;
                    break;
                }
            }
            if (found_gi >= 0) {
                int nid = goods_rows[found_gi * 6 + 2];
                int qty = goods_rows[found_gi * 6 + 3];
                int gprice = goods_rows[found_gi * 6 + 4];
                int base_p = goods_rows[found_gi * 6 + 5];
                int ni = nid - 90011;
                if (ni >= 0 && ni < NUM_NOTES) {
                    for (int j = 0; j < NUM_NOTES; ++j) n_after[j] = notes[j];
                    n_after[ni] += qty;
                    melody_core(n_after, tbl, note_budget, nullptr, 100.0, 10.0, mel_after);

                    int d_lv1_raw = mel_after.lv1_before - cur_mel.lv1_before;
                    int d_lv1_mod = mel_after.lv1_after - cur_mel.lv1_after;
                    int d_sum_raw = mel_after.sum_lv_before - cur_mel.sum_lv_before;
                    int d_sum_mod = mel_after.sum_lv_after - cur_mel.sum_lv_after;
                    int d_moved = cur_mel.notes_moved - mel_after.notes_moved;
                    double def_before = static_cast<double>(lv1_def[ni]);
                    double def_reduced = def_before < static_cast<double>(qty) ? def_before : static_cast<double>(qty);
                    double gp_denom = gprice > 50 ? static_cast<double>(gprice) : 50.0;
                    double bp_denom = base_p > 1 ? static_cast<double>(base_p) : 1.0;

                    row[35] = static_cast<float>(qty / 15.0);
                    row[36] = (gprice < base_p) ? 1.0f : 0.0f;
                    row[37] = static_cast<float>((base_p - gprice) / bp_denom);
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
                    row[48] = (nid == 90016 || nid == 90022 || nid == 90012) ? 1.0f : 0.0f;
                    row[49] = static_cast<float>(notes[ni] / 60.0);
                    row[50] = static_cast<float>((d_lv1_mod * 100.0) / gp_denom);
                    row[51] = static_cast<float>((d_sum_mod * 100.0) / gp_denom);
                    row[52] = static_cast<float>((def_reduced * 10.0) / gp_denom);
                }
            }
        } else if (kind == 7) {  // EVENT_OPTION
            int opt = a_idx;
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
                for (int j = 0; j < NUM_NOTES; ++j) n_after[j] = notes[j];
                n_after[ni] += qty;
                melody_core(n_after, tbl, note_budget, nullptr, 100.0, 10.0, mel_after);
                row[60] = static_cast<float>((mel_after.lv1_after - cur_mel.lv1_after) / 3.0);
                row[61] = static_cast<float>((mel_after.sum_lv_after - cur_mel.sum_lv_after) / 4.0);
                double def_red = static_cast<double>(lv1_def[ni]) < static_cast<double>(qty)
                    ? static_cast<double>(lv1_def[ni])
                    : static_cast<double>(qty);
                row[62] = static_cast<float>(def_red / 10.0);
            }
            if (opt == 10301 || opt == 10401) {
                double pay_n = (opt == 10301) ? 5.0 : 10.0;
                row[63] = (total_lv1_surp >= pay_n + 5.0) ? 1.0f : 0.0f;
                row[64] = static_cast<float>(clamp_d((total_lv1_surp - pay_n) / 30.0, -1.0, 2.0));
            }
        } else if (kind == 2) {  // BUY (drink)
            row[65] = (atype == 2) ? 1.0f : 0.0f;
            row[66] = (atype == 1) ? 1.0f : 0.0f;
            row[67] = (m6_unacq > 0) ? 1.0f : 0.0f;
        } else if (kind == 4) {  // ENHANCE
            row[65] = (m6_unlocked_def > pot_budget) ? 1.0f : 0.0f;
            row[66] = static_cast<float>(free_enh);
        } else if (kind == 5) {  // RESTOCK
            row[65] = (!cur_mel.all_lv1_after) ? 1.0f : 0.0f;
            row[66] = (!brew_res.all_must6_after) ? 1.0f : 0.0f;
            row[67] = (floor >= 19) ? 1.0f : 0.0f;
        }

        // [68:76] v2 shop economy & anti-burn reroll features
        double coins_after_proj = projected_shop_coins - static_cast<double>(price);
        bool breaches_safe = (price > 0 && shops_remaining > 0 && coins_after_proj < safe_reserve);
        row[68] = static_cast<float>(clamp_d((coins_after_proj - safe_reserve) / 1000.0, -1.0, 2.0));
        row[69] = breaches_safe ? 1.0f : 0.0f;
        row[70] = (breaches_safe && floor >= 13) ? 1.0f : 0.0f;
        if (kind == 1) {  // REROLL
            row[71] = (page_is_ordinary_pool > 0.5f) ? 1.0f : 0.0f;
            row[72] = (page_is_targeted_pool > 0.5f) ? 1.0f : 0.0f;
            row[73] = (floor >= 12) ? static_cast<float>((floor - 11) / 9.0) : 0.0f;
            row[74] = (shops_remaining > 0)
                ? static_cast<float>(clamp_d((safe_reserve - coins_after_proj) / (safe_reserve > 100.0 ? safe_reserve : 100.0), 0.0, 1.5))
                : 0.0f;
            row[75] = offer_has_useful ? 1.0f : 0.0f;
        }
    }
}

}  // namespace

// ============================================================================
// Exported C ABI functions
// ============================================================================

STELLA_API int32_t stella_abi_version() {
    return STELLA_ABI_VER;
}

STELLA_API void stella_optimize_potentials_brew(
    int32_t n,
    const int32_t* target,
    const int32_t* actual,
    const uint8_t* must_max6,
    const double* priority_weight,
    int32_t budget,
    double w_must6,
    double w_secondary,
    double w_extra,
    double all_must6_bonus,
    int32_t* out_modified_levels,
    int32_t* out_summary
) {
    BrewResult res;
    brew_core(n, target, actual, must_max6, priority_weight, budget, w_must6, w_secondary, w_extra, all_must6_bonus, res);
    int limit = n < 64 ? n : 64;
    for (int i = 0; i < limit; ++i) out_modified_levels[i] = res.mod_levels[i];
    out_summary[0] = res.points_moved;
    out_summary[1] = res.must6_total;
    out_summary[2] = res.must6_unlocked;
    out_summary[3] = res.must6_maxed_before;
    out_summary[4] = res.must6_maxed_after;
    out_summary[5] = (res.all_must6_before ? 1 : 0) | (res.all_must6_after ? 2 : 0);
}

STELLA_API void stella_optimize_notes_melody(
    const int32_t* orig_notes,
    int32_t g_count,
    const int32_t* group_tier_offsets,
    const int32_t* tier_req_offsets,
    const int32_t* req_note_idx,
    const int32_t* req_cnt,
    int32_t budget,
    const double* group_extra_weights,
    double w_lv1,
    double w_extra_lv,
    int32_t* out_modified_notes,
    int32_t* out_levels_before,
    int32_t* out_levels_after,
    int32_t* out_summary
) {
    ConcertoTables tbl{g_count, group_tier_offsets, tier_req_offsets, req_note_idx, req_cnt};
    MelodyResult res;
    melody_core(orig_notes, tbl, budget, group_extra_weights, w_lv1, w_extra_lv, res);
    for (int j = 0; j < NUM_NOTES; ++j) out_modified_notes[j] = res.mod_notes[j];
    int gc = g_count < 16 ? g_count : 16;
    for (int g = 0; g < gc; ++g) {
        out_levels_before[g] = res.lv_before[g];
        out_levels_after[g] = res.lv_after[g];
    }
    out_summary[0] = res.notes_moved;
    out_summary[1] = res.lv1_before;
    out_summary[2] = res.lv1_after;
    out_summary[3] = res.extra_levels_after;
}

STELLA_API void stella_encode_pure_actions(
    int32_t h_count,
    const int32_t* h_rows,
    const int32_t* pool_offsets,
    const int32_t* pool_targets,
    int32_t ebel_count,
    const int32_t* ebel_gf,
    const float* ebel_prob,
    int32_t cbel_count,
    const int32_t* cbel_gf,
    const float* cbel_prob,
    const int32_t* scalars,
    const int32_t* stock,
    int32_t offer_count,
    const int32_t* offer_rows,
    int32_t seen_count,
    const int32_t* seen_events,
    int32_t ev_opt_count,
    const int32_t* ev_options,
    int32_t pure_act_count,
    const int32_t* pure_act_rows,
    float* out_rows
) {
    encode_pure_actions_impl(
        h_count, h_rows, pool_offsets, pool_targets,
        ebel_count, ebel_gf, ebel_prob,
        cbel_count, cbel_gf, cbel_prob,
        scalars, stock, offer_count, offer_rows,
        seen_count, seen_events, ev_opt_count, ev_options,
        pure_act_count, pure_act_rows, out_rows
    );
}

STELLA_API void stella_encode_joint_features(
    int32_t h_count,
    const int32_t* h_rows,
    const int32_t* pool_offsets,
    const int32_t* pool_targets,
    const int32_t* notes,
    const uint8_t* drop_mask,
    int32_t g_count,
    const int32_t* group_tier_offsets,
    const int32_t* tier_req_offsets,
    const int32_t* req_note_idx,
    const int32_t* req_cnt,
    const int32_t* scalars,
    const int32_t* stock,
    int32_t pot_budget,
    int32_t note_budget,
    int32_t offer_count,
    const int32_t* offer_rows,
    int32_t goods_count,
    const int32_t* goods_rows,
    int32_t action_count,
    const int32_t* action_rows,
    const int32_t* joint_to_pure,
    float* out_cond_state,
    float* out_cond_actions
) {
    ConcertoTables tbl{g_count, group_tier_offsets, tier_req_offsets, req_note_idx, req_cnt};
    encode_joint_features_impl(
        h_count, h_rows, pool_offsets, pool_targets,
        notes, drop_mask, tbl,
        scalars, stock, pot_budget, note_budget,
        offer_count, offer_rows, goods_count, goods_rows,
        action_count, action_rows, joint_to_pure,
        out_cond_state, out_cond_actions
    );
}

STELLA_API void stella_encode_joint_menu_fused(
    int32_t h_count,
    const int32_t* h_rows,
    const int32_t* pool_offsets,
    const int32_t* pool_targets,
    int32_t ebel_count,
    const int32_t* ebel_gf,
    const float* ebel_prob,
    int32_t cbel_count,
    const int32_t* cbel_gf,
    const float* cbel_prob,
    const int32_t* notes,
    const uint8_t* drop_mask,
    int32_t g_count,
    const int32_t* group_tier_offsets,
    const int32_t* tier_req_offsets,
    const int32_t* req_note_idx,
    const int32_t* req_cnt,
    const int32_t* scalars,
    const int32_t* stock,
    int32_t pot_budget,
    int32_t note_budget,
    int32_t offer_count,
    const int32_t* offer_rows,
    int32_t seen_count,
    const int32_t* seen_events,
    int32_t ev_opt_count,
    const int32_t* ev_options,
    int32_t goods_count,
    const int32_t* goods_rows,
    int32_t pure_act_count,
    const int32_t* pure_act_rows,
    int32_t action_count,
    const int32_t* action_rows,
    const int32_t* joint_to_pure,
    float* out_pure_rows,
    float* out_cond_state,
    float* out_cond_actions
) {
    encode_pure_actions_impl(
        h_count, h_rows, pool_offsets, pool_targets,
        ebel_count, ebel_gf, ebel_prob,
        cbel_count, cbel_gf, cbel_prob,
        scalars, stock, offer_count, offer_rows,
        seen_count, seen_events, ev_opt_count, ev_options,
        pure_act_count, pure_act_rows, out_pure_rows
    );
    ConcertoTables tbl{g_count, group_tier_offsets, tier_req_offsets, req_note_idx, req_cnt};
    encode_joint_features_impl(
        h_count, h_rows, pool_offsets, pool_targets,
        notes, drop_mask, tbl,
        scalars, stock, pot_budget, note_budget,
        offer_count, offer_rows, goods_count, goods_rows,
        action_count, action_rows, joint_to_pure,
        out_cond_state, out_cond_actions
    );
}
