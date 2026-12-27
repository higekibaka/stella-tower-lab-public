#pragma once

#include <cstdint>

#if defined(_WIN32)
#define STELLA_SIM_API extern "C" __declspec(dllexport)
#else
#define STELLA_SIM_API extern "C" __attribute__((visibility("default")))
#endif

namespace stella_native {

constexpr int32_t STELLA_SIM_ABI_VER = 3;
constexpr int32_t MAX_POT_LV = 6;
constexpr int32_t MIN_ACQ_LV = 1;
constexpr int32_t MAX_MOD_NOTE = 99;
constexpr int32_t NUM_NOTES = 13;
constexpr int32_t COND_STATE_DIM = 172;
constexpr int32_t COND_ACTION_DIM = 88;
constexpr int32_t PURE_STATE_DIM = 809;
constexpr int32_t PURE_FEATURE_DIM = 958;
constexpr int32_t BELIEF_DIM = 21;  // (g in 0..4, f in 0..3) + (5, 0)
constexpr int32_t MAX_ACTIONS = 24;
constexpr int32_t MAX_GOODS = 8;
constexpr int32_t MAX_H_ROWS = 36;
constexpr int32_t MAX_OFFERS = 3;
constexpr int32_t MAX_EV_OPTS = 12;

// Bitmask of events (eid 101..128 -> bit eid-101) exposing a visible SKIP_EVENT (option 0) button
// in CN 2.0.0 live MaaStellaSora client (event_rules.json + event_policy.py + events.py).
// Verified across all 28 events 101..128: 0 events expose option 0 -> mask == 0u.
constexpr uint32_t EVENTS_ALLOWING_SKIP_MASK = 0u;

inline bool event_allows_skip(int32_t eid) {
    if (eid < 101 || eid > 128) return false;
    return ((EVENTS_ALLOWING_SKIP_MASK >> (eid - 101)) & 1u) != 0u;
}

// Phase IDs (match fast_bridge.py PHASE_TO_ID)
enum PhaseId : int32_t {
    PHASE_ADVANCE = 0,
    PHASE_CORE = 1,
    PHASE_DRAW = 2,
    PHASE_EVENT_DRAW = 3,
    PHASE_SHOP_UNSEEN = 4,
    PHASE_PAGE = 5,
    PHASE_ENHANCE_PAGE = 6,
    PHASE_EVENT = 7,
    PHASE_SHOP = 8,
    PHASE_END = 9,
};

// Return phase IDs (match fast_bridge.py RETURN_TO_ID)
enum ReturnPhaseId : int32_t {
    RET_ADVANCE = 0,
    RET_SHOP = 1,
    RET_END = 2,
};

// Rarity IDs (match fast_bridge.py RARITY_TO_ID)
enum RarityId : int32_t {
    RARITY_REGULAR = 0,
    RARITY_COMMON = 1,
    RARITY_RARE = 2,
    RARITY_NONE = -1,
};

// RoleMode IDs (match fast_bridge.py MODE_TO_ID)
enum RoleModeId : int32_t {
    MODE_ANY = 0,
    MODE_MAIN = 1,
    MODE_BOUND = 2,
};

// Joint action kinds (match fast_bridge.py JOINT_KIND_TO_ID)
enum JointKindId : int32_t {
    JK_SELECT = 0,
    JK_REROLL = 1,
    JK_BUY = 2,
    JK_BUY_NOTE = 3,
    JK_ENHANCE = 4,
    JK_RESTOCK = 5,
    JK_LEAVE = 6,
    JK_EVENT_OPTION = 7,
    JK_SKIP_EVENT = 8,
};

// Pure action kinds (match fast_bridge.py PURE_KIND_TO_ID)
enum PureKindId : int32_t {
    PK_SELECT = 0,
    PK_REROLL = 1,
    PK_ENHANCE = 2,
    PK_BUY = 3,
    PK_RESTOCK = 4,
    PK_LEAVE = 5,
    PK_EVENT_OPTION = 6,
    PK_SKIP_EVENT = 7,
    PK_CONTINUE = 8,
    PK_ADVANCE = 9,
    PK_CONFIRM_CORE = 10,
    PK_GENERATE_PAGE = 11,
    PK_GENERATE_EVENT = 12,
    PK_OPEN_SHOP = 13,
};

// Shelf cause IDs
enum ShelfCauseId : int32_t {
    CAUSE_NONE = 0,
    CAUSE_INITIAL = 1,
    CAUSE_RESTOCK = 2,
};

// Packed objective configuration passed from Python
struct ObjectiveConfigC {
    double w_must6_level;
    double penalty_must6_unacquired;
    double bonus_all_must6;
    double w_concerto_lv1;
    double bonus_all_concerto_lv1;
    double bonus_graduated;
    double w_secondary_level;
    double w_concerto_extra_level;
    double w_extra_potential;
    double w_note_total;
    int32_t has_group_extra_weights;
    double group_extra_weights[16];
    int32_t n_preferred_notes;
    int32_t preferred_note_indices[13];
    double w_preferred_note;
    double w_smooth_must6_progress;
    double w_smooth_unlock_ratio;
    double bonus_all_must6_unlocked;
    int32_t enforce_score_gate;
};

// Packed public snapshot passed to stella_sim_spawn_from_public (STRICTLY public fields ONLY)
struct PublicSnapshotC {
    // Core public scalars
    int32_t phase;
    int32_t node;
    int32_t floor;
    int32_t shopOrdinal;
    int32_t shopReturnPhase;
    int32_t coins;
    int32_t freeEnhance;
    int32_t paidIndex;
    int32_t restocks;
    int32_t firstInitial;
    int32_t P;
    int32_t Q;
    int32_t h;
    int32_t cap;
    int32_t k;
    int32_t eventId;
    int32_t has_source;
    int32_t src_rarity;
    int32_t src_roleMode;
    int32_t src_boundRole;
    int32_t src_returnPhase;
    int32_t src_rerollAllowed;

    // Core public arrays
    int32_t h_count;
    int32_t h_rows[MAX_H_ROWS * 5];
    int32_t pool_lens[6];
    int32_t pools[6 * 9];
    int32_t stock[6];
    int32_t offer_count;
    int32_t offer_rows[MAX_OFFERS * 7];
    uint32_t seen_mask;
    int32_t ev_opt_count;
    int32_t ev_options[MAX_EV_OPTS];

    // Core public beliefs (21 slots: idx = g==5 ? 20 : g*4+f)
    double eBel[BELIEF_DIM];
    double cBel[BELIEF_DIM];

    // Joint public fields
    int32_t notes[NUM_NOTES];
    int32_t goods_count;
    // Per good (10 ints): sid, is_note, note_id, quantity, base_price, price, role, generation, cause, purchased
    int32_t goods_rows[MAX_GOODS * 10];
    int32_t shelf_generation;
    int32_t shelf_cause;
    int32_t ev_disabled_count;
    int32_t ev_disabled[MAX_EV_OPTS];
    int32_t event_option_cnt;  // -1 if None, else 0..2
    int32_t steps;
};

// Packed note posterior candidate row (36 int32s matching PublicNoteBelief.candidate_table())
// [0]=bonus_budget, [1]=early_extra_floor, [2]=middle_extra_floor,
// [3]=late_extra_0, [4]=late_extra_1, [5]=surprise_used, [6]=surprise_failures,
// [7]=boss_need_recovery, [8]=opening_issued, [9]=supply_issued,
// [10..22]=type_counts_B[13], [23..35]=type_counts_E[13]
constexpr int32_t NOTE_CAND_STRIDE = 36;

// Packed terminal evaluation output per environment
struct TerminalEvalC {
    double tiered_reward;
    int32_t mod_graduated;
    int32_t mod_all_must6;
    int32_t mod_all_concerto_lv1;
    int32_t raw_graduated;
    int32_t raw_all_must6;
    int32_t raw_all_concerto_lv1;
    int32_t mod_must6_maxed;
    int32_t mod_must6_unlocked;
    int32_t must6_total;
    int32_t mod_concerto_lv1_count;
    int32_t mod_concerto_level_sum;
    int32_t raw_concerto_lv1_count;
    int32_t raw_concerto_level_sum;
    int32_t mod_potential_effective;
    int32_t raw_potential_effective;
    int32_t build_score_estimate;
    int32_t pot_points_moved;
    int32_t note_points_moved;
};

// Packed environment snapshot for Python inspection / parity verification
struct EnvInspectC {
    PublicSnapshotC pub;
    int32_t act_count;
    // Per action (5 ints): joint_kind_id, index, price, type, sid
    int32_t actions[MAX_ACTIONS * 5];
    int32_t pure_act_count;
    // Per pure action (4 ints): pure_kind_id, index, price, type
    int32_t pure_actions[MAX_ACTIONS * 4];
    int32_t joint_to_pure[MAX_ACTIONS];
};

// Packed neural model configuration (layout-identical to stella_nn::StellaNNModelConfig)
struct NNModelConfigC {
    int32_t width;
    int32_t state_blocks;
    int32_t action_blocks;
    int32_t pure_root_dim;
    int32_t pure_action_dim;
    int32_t cond_state_dim;
    int32_t cond_action_dim;
    int32_t tail_hidden_dim;
    int32_t head_hidden_dim;
    int32_t max_coins;
    float eff_scale;
    int32_t precision_mode;  // 0=FP32, 1=F16C, 2=W8A32
    int32_t dual_stage_head; // 0=single q_head, 1=dual-stage gated residual head
    int32_t stage_gate_dim;  // stage_gate hidden dim (64 when dual_stage_head!=0)
};

// Packed 0.55M Rollout Tiny-Net config (layout-identical to stella_nn::StellaTinyNNConfig)
struct TinyNNModelConfigC {
    int32_t pure_state_dim;   // 809
    int32_t pure_action_dim;  // 149
    int32_t cond_state_dim;   // 148..172
    int32_t cond_action_dim;  // 68..88
    int32_t root_dim;         // 192
    int32_t root_hidden;      // 256
    int32_t root_blocks;      // 2
    int32_t act_dim;          // 160
    int32_t act_hidden;       // 256
    int32_t act_blocks;       // 1
    int32_t has_aux_head;     // 0 or 1
    int32_t aux_hidden;       // 64
    int32_t precision_mode;   // 0=FP32, 1=F16C, 2=W8A32
};

// Summary returned by stella_sim_rollout_to_end_fused (layout-identical to stella_nn::RolloutSummaryC)
struct RolloutSummaryC {
    int32_t steps_executed;
    int32_t nn_forwards;
    int32_t trivial_steps;
    int32_t timed_out;
    int32_t completed_envs;
    double elapsed_ms;
};

}  // namespace stella_native

// ============================================================================
// Exported C ABI
// ============================================================================

STELLA_SIM_API int32_t stella_sim_abi_version();

// Create a batch of B fresh full-tower episodes from initial pools + rules + seeds.
// core_seeds[B], note_seeds[B] are 64-bit unsigned seeds matching Python Random(seed) & canonical_seed.
STELLA_SIM_API void* stella_sim_create_episodes(
    int32_t batch_size,
    const int32_t* initial_pools_36,      // 6 pools flattened: 3,9,3,9,3,9 = 36 ints
    const int32_t* initial_supply_13,     // auxiliary supply / initial_notes [13]
    int32_t n_D, const int32_t* pool_D,
    int32_t n_C, const int32_t* pool_C,
    int32_t n_N, const int32_t* pool_N,
    int32_t g_count,
    const int32_t* group_tier_offsets,
    const int32_t* tier_req_offsets,
    const int32_t* req_note_idx,
    const int32_t* req_cnt,
    const int32_t* tier_scores,           // [group_tier_offsets[g_count]] concerto score per tier (nullable)
    const stella_native::ObjectiveConfigC* obj_cfg,
    int32_t pot_budget,
    int32_t note_budget,
    const uint64_t* core_seeds,
    const uint64_t* note_seeds
);

// Spawn num_particles independent trajectories STRICTLY from public state snapshot + public belief.
// If n_note_candidates > 0: samples note_latent from (note_candidates[n_note_candidates * 36], note_weights[n_note_candidates])
// with processed_floors[n_processed_floors].
// If n_note_candidates == 0: falls back to floor-consistent prior sampling from allocation_prior & core.node.
// Core latent (gE, fE, gC, fC) is always sampled from snapshot->eBel and snapshot->cBel.
// Per-particle latent & future RNG streams are deterministically derived from crn_seed + particle_idx.
STELLA_SIM_API void* stella_sim_spawn_from_public(
    const stella_native::PublicSnapshotC* snapshot,
    int32_t n_D, const int32_t* pool_D,
    int32_t n_C, const int32_t* pool_C,
    int32_t n_N, const int32_t* pool_N,
    int32_t g_count,
    const int32_t* group_tier_offsets,
    const int32_t* tier_req_offsets,
    const int32_t* req_note_idx,
    const int32_t* req_cnt,
    const int32_t* tier_scores,
    const stella_native::ObjectiveConfigC* obj_cfg,
    int32_t pot_budget,
    int32_t note_budget,
    int32_t n_note_candidates,
    const int32_t* note_candidates,       // [n_note_candidates * 36] or nullptr
    const double* note_weights,           // [n_note_candidates] or nullptr
    int32_t n_processed_floors,
    const int32_t* processed_floors,      // [n_processed_floors] or nullptr
    int32_t num_particles,
    uint64_t crn_seed
);

// CRN clone: creates a new batch of size (k_copies * src_batch_size).
// Copy c (0..k_copies-1), particle m (0..src_batch_size-1) is placed at index (c * src_batch_size + m)
// with IDENTICAL public state, latent state, and both RNG states.
STELLA_SIM_API void* stella_sim_clone_batch(const void* src_handle, int32_t k_copies);

// Selective gather/clone: creates a new batch of size n_indices where env i is a clone of src[indices[i]].
STELLA_SIM_API void* stella_sim_clone_indices(const void* src_handle, int32_t n_indices, const int32_t* indices);

// Destroy handle and free memory.
STELLA_SIM_API void stella_sim_destroy(void* handle);

// Query batch metadata
STELLA_SIM_API int32_t stella_sim_batch_size(const void* handle);

// Get active indices (where phase != END) and done_mask[B] (1=done, 0=active). Returns count of active envs.
STELLA_SIM_API int32_t stella_sim_get_active(
    const void* handle,
    int32_t* out_active_indices,          // [B] nullable
    uint8_t* out_done_mask                // [B] nullable
);

// Get basic status vectors for all B envs (any pointer may be null).
STELLA_SIM_API void stella_sim_get_status(
    const void* handle,
    int32_t* out_phases,                  // [B]
    int32_t* out_floors,                  // [B]
    int32_t* out_coins,                   // [B]
    int32_t* out_steps,                   // [B]
    int32_t* out_act_counts,              // [B]
    int32_t* out_pure_counts              // [B]
);

// Compute total_A and total_P for a list of active_indices before allocating/reusing encode buffers.
STELLA_SIM_API void stella_sim_measure_encode(
    const void* handle,
    int32_t n_active,
    const int32_t* active_indices,        // [n_active]
    int32_t* out_total_actions,
    int32_t* out_total_pure
);

// Fused batch encoding for active_indices[0..n_active-1].
// Writes contiguous:
//   out_cond_state:   [n_active * 172] float32
//   out_cond_actions: [total_A * 88] float32
//   out_pure_rows:    [total_P * 958] float32 (each active env emits max(1, pure_act_count) rows)
//   out_joint_to_pure:[total_A] int64
//   out_act_offsets:  [n_active + 1] int32
//   out_pure_offsets: [n_active + 1] int32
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
);

// Step active_indices[0..n_active-1] with chosen_action_indices[0..n_active-1], draining forced phases.
// Writes out_done_mask[B] (if non-null) and returns number of remaining active envs across the full batch.
// Returns -1 if any chosen action index is out of range for a non-terminal env.
STELLA_SIM_API int32_t stella_sim_batch_step(
    void* handle,
    int32_t n_active,
    const int32_t* active_indices,
    const int32_t* chosen_action_indices,
    uint8_t* out_done_mask                // [B] nullable
);

// Evaluate exact brew + melody + tiered reward for all B envs (or subset if n_indices > 0).
STELLA_SIM_API void stella_sim_batch_terminal_eval(
    const void* handle,
    int32_t n_indices,                    // 0 means all B envs
    const int32_t* indices,               // nullable when n_indices == 0
    stella_native::TerminalEvalC* out_evals
);

// Inspect single env public state & legal actions (for unit tests / debugging). Returns 0 on success.
STELLA_SIM_API int32_t stella_sim_inspect_env(
    const void* handle,
    int32_t env_idx,
    stella_native::EnvInspectC* out_inspect
);

// Toggle strict live-event SKIP_EVENT filtering (1=strict live CN 2.0.0 default, 0=legacy)
// on a batch handle (copy-on-write config so clones remain isolated) and recompute legal actions.
STELLA_SIM_API int32_t stella_sim_set_strict_live_events(
    void* handle,
    int32_t strict_live_events
);

// Toggle shop BUY_NOTE legality on a batch handle (1=allow BUY_NOTE default, 0=disable note buying)
// on a copy-on-write config and recompute legal actions immediately.
STELLA_SIM_API int32_t stella_sim_set_allow_buy_note(
    void* handle,
    int32_t allow_buy_note
);

// ============================================================================
// Exported C ABI: Native AVX2+FMA / F16C / Scalar Neural Policy & Fused Rollout
// ============================================================================

// Query runtime CPU SIMD capabilities: out_caps[0]=AVX2, [1]=FMA, [2]=F16C.
STELLA_SIM_API void stella_nn_cpu_caps(int32_t out_caps[3]);

// Return expected float32 element count in canonical flat weight payload for `cfg`.
STELLA_SIM_API uint64_t stella_nn_expected_floats(const stella_native::NNModelConfigC* cfg);

// Create immutable neural policy handle from flat float32 weights + static projector tables.
STELLA_SIM_API void* stella_nn_create(
    const stella_native::NNModelConfigC* cfg,
    const float* flat_weights,
    uint64_t n_floats,
    const float* route_table_564,
    const float* event_prob_348,
    const float* event_delta_348
);

// Destroy neural policy handle.
STELLA_SIM_API void stella_nn_destroy(void* nn_handle);

// Batched neural forward (rollout_only=1 skips state_val/prob heads; rollout_only=0 fills all non-null outputs).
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
);

// Batched state-value & graduation-prob leaf evaluator (skips action trunk).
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
);

// Pure in-C++ fused rollout loop: encode -> NN -> argmax -> step until END / max_steps / deadline_ms.
// Zero Python/ctypes crossing per step!
// Writes:
//   out_done_mask[B]:          1=reached END, 0=truncated/timed_out (nullable)
//   out_evals[B]:              exact TerminalEvalC for completed envs (and all envs when return_leaf_val==0) (nullable)
//   out_leaf_v_state[B]:       leaf V(s) for unfinished envs when return_leaf_val!=0 (NaN for finished) (nullable)
//   out_leaf_state_probs[B*3]: leaf [P_grad, P_must6, P_conc1] for unfinished envs when return_leaf_val!=0 (nullable)
//   out_summary:               rollout step/nn/timeout/timing counters (nullable)
STELLA_SIM_API int32_t stella_sim_rollout_to_end_fused(
    void* sim_handle,
    const void* nn_handle,
    int32_t max_steps,
    double deadline_ms,
    int32_t num_threads,
    int32_t return_leaf_val,
    uint8_t* out_done_mask,
    stella_native::TerminalEvalC* out_evals,
    float* out_leaf_v_state,
    float* out_leaf_state_probs,
    stella_native::RolloutSummaryC* out_summary
);

// ============================================================================
// Exported C ABI: 0.55M L3-Resident Rollout Tiny-Net & Fused Rollout Loop
// ============================================================================

STELLA_SIM_API uint64_t stella_tiny_nn_expected_floats(const stella_native::TinyNNModelConfigC* cfg);

STELLA_SIM_API void* stella_tiny_nn_create(
    const stella_native::TinyNNModelConfigC* cfg,
    const float* flat_weights,
    uint64_t n_floats
);

STELLA_SIM_API void stella_tiny_nn_destroy(void* tiny_nn_handle);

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
);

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
);

STELLA_SIM_API int32_t stella_sim_rollout_to_end_tiny_fused(
    void* sim_handle,
    const void* tiny_nn_handle,
    int32_t max_steps,
    double deadline_ms,
    int32_t num_threads,
    int32_t return_leaf_val,
    uint8_t* out_done_mask,
    stella_native::TerminalEvalC* out_evals,
    float* out_leaf_v_state,
    float* out_leaf_state_probs,
    stella_native::RolloutSummaryC* out_summary
);
