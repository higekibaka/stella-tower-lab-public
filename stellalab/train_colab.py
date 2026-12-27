"""Colab G4 (96GB Blackwell) 条件化潜能+音符联合抓牌模型训练引擎。

支持两阶段训练与断点续训：
1. `--stage universal`: 全谱系通用联合底座（35% 六属顶配32队 + 35% 广谱单核/双核/后排核 + 30% 原版4960）
   × 4 档修改道具条件开关 (0/0, 5/0, 0/15, 5/15) + 早退毕业率校准头。
2. `--stage specialize_light_dust`: 基于通用底座对光尘沙双版本（一图流69级 + 夜猫咪80级冲50潜）× 4 套顶配光秘纹深度特化。

核心算法：多进程独立 GPU 批推理自博弈 + 关键分叉点 CRN (Common Random Numbers) 同种子配对精标
+ 绝对价值/配对优势/校准概率联合回归 + 独立验证种子门控晋级。
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
from random import Random
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.multiprocessing as mp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import ensure_trainer_on_path
from stellalab.env import make_joint_episode
from stellalab.features_joint import (
    COND_ACTION_DIM,
    COND_STATE_DIM,
    encode_joint_menu,
    is_fast_cpp_active,
    set_fast_cpp_enabled,
)
from stellalab.model_cond import CADENZA_II_PT, ConditionedJointGradNet
from stellalab.objectives import (
    BUDGET_MODES,
    DEFAULT_UNIVERSAL_OBJECTIVE,
    ModifierBudget,
    TieredObjectiveConfig,
    evaluate_terminal_state,
    make_rsi_training_objective,
    make_v2_training_objective,
)
from stellalab.presets_full import (
    draw_setup_for_element,
    load_meta_32_presets,
    preset_code_to_six_pools,
    sample_universal_task,
)
from stellalab.teams import build_light_dust_guide_spec

# 4 档道具采样分布：重点覆盖双道具保毕业(5/15)与纯裸凹(0/0)，同时保留单道具(5/0, 0/15)
BUDGET_SAMPLE_WEIGHTS = (0.24, 0.13, 0.13, 0.50)

# 冻结留出评测种子物理禁区（覆盖 5/15 档 2026880000 与 0/0 裸凹档 2027380000，训练与验证严禁触碰）
BLIND_EVAL_SEED_BASE = 2026880000
BLIND_EVAL_SEED_BASES = (BLIND_EVAL_SEED_BASE, BLIND_EVAL_SEED_BASE + 500000)
BLIND_EVAL_SEED_MARGIN = 60000

# v2 6 桶 CRN 分叉配额（新增中后期含刷新桶 PAGE_LATE_REROLL，根治 F19/F20 盲目烧币）
BRANCH_BUCKET_QUOTAS: tuple[tuple[str, float], ...] = (
    ("PAGE_LATE_REROLL", 0.20),
    ("PAGE_CRITICAL", 0.18),
    ("PAGE_REGULAR", 0.17),
    ("SHOP", 0.23),
    ("ENHANCE_PAGE", 0.11),
    ("EVENT", 0.11),
)


def validate_val_seed_base(val_seed_base: int) -> None:
    """物理拦截冻结留出评测双档种子 (2026880000 / 2027380000) 及其 +50000 偏移冲突区间，严防训练/验证污染留出集。"""
    seed_i = int(val_seed_base)
    for forbidden in BLIND_EVAL_SEED_BASES:
        if seed_i == forbidden or abs(seed_i - forbidden) < BLIND_EVAL_SEED_MARGIN:
            raise ValueError(
                f"Forbidden val_seed_base={seed_i}: collides with blind test seed range around {forbidden}. "
                "Use 2026990000 (stage 1) or 2026970000 (stage 2)."
            )


def _resolve_episode_factory(use_fast_cpp: bool):
    """配置 C++17 快速后端开关并返回可用的对局工厂函数（不可用时无缝回退纯 Python）。"""
    set_fast_cpp_enabled(bool(use_fast_cpp))
    if use_fast_cpp:
        try:
            from stellalab.fast_env import make_fast_joint_episode

            return make_fast_joint_episode
        except Exception:
            pass
    return make_joint_episode


def _verify_fast_cpp_backend(rules) -> dict[str, Any]:
    """开机自检 C++17 快速编码器 + FastJointEpisode 逐比特一致性与单核加速比。"""
    if not is_fast_cpp_active():
        return {"active": False, "reason": "native_lib_unavailable"}

    ensure_trainer_on_path()
    from integrated_r3.stella.environment import legal_actions as pure_legal_fn
    from stella.note_rules import NoteSetup

    guide = build_light_dust_guide_spec()
    setup = NoteSetup(
        tower=guide.tower,
        main_disc_ids=guide.loadout_variants[0][0],
        auxiliary_discs=guide.loadout_variants[0][1],
        lead_element=guide.lead_element,
    )
    ep_factory = _resolve_episode_factory(True)
    ep_py = make_joint_episode(guide.pools, seed=2026200099, setup=setup, name="cpp_check", group="check")
    ep_fast = ep_factory(guide.pools, seed=2026200099, setup=setup, name="cpp_check", group="check")
    budget = ModifierBudget(5, 15)

    max_pure_err = 0.0
    max_state_err = 0.0
    max_act_err = 0.0
    t_py = 0.0
    t_fast = 0.0
    steps_checked = 0

    while (not ep_py.done) and (not ep_fast.done) and steps_checked < 50:
        if len(ep_py.actions) == 1:
            ep_py.step(ep_py.actions[0])
            ep_fast.step(ep_fast.actions[0])
            continue
        t0 = time.perf_counter()
        f_py = encode_joint_menu(
            ep_py.state, ep_py.actions, rules, budget, pure_legal_actions_fn=pure_legal_fn, use_fast_cpp=False
        )
        t_py += time.perf_counter() - t0

        t1 = time.perf_counter()
        f_fast = encode_joint_menu(
            ep_fast.state, ep_fast.actions, rules, budget, pure_legal_actions_fn=pure_legal_fn, use_fast_cpp=True
        )
        t_fast += time.perf_counter() - t1

        if f_py["pure_rows"].shape != f_fast["pure_rows"].shape or not np.array_equal(
            f_py["joint_to_pure"], f_fast["joint_to_pure"]
        ):
            raise RuntimeError("C++17 fast backend shape/joint_to_pure mismatch against Python reference!")
        max_pure_err = max(max_pure_err, float(np.max(np.abs(f_py["pure_rows"] - f_fast["pure_rows"]))))
        max_state_err = max(max_state_err, float(np.max(np.abs(f_py["cond_state"] - f_fast["cond_state"]))))
        max_act_err = max(max_act_err, float(np.max(np.abs(f_py["cond_actions"] - f_fast["cond_actions"]))))

        act_idx = steps_checked % len(ep_py.actions)
        ep_py.step(ep_py.actions[act_idx])
        ep_fast.step(ep_fast.actions[act_idx])
        steps_checked += 1

    if ep_py.state.core.H != ep_fast.state.core.H or ep_py.state.notes != ep_fast.state.notes:
        raise RuntimeError("FastJointEpisode state diverged from make_joint_episode!")
    if max(max_pure_err, max_state_err, max_act_err) > 1e-4:
        raise RuntimeError(
            f"C++17 fast backend numeric drift too large: pure={max_pure_err:.2e}, state={max_state_err:.2e}, act={max_act_err:.2e}"
        )
    return {
        "active": True,
        "steps_checked": steps_checked,
        "max_pure_err": max_pure_err,
        "max_state_err": max_state_err,
        "max_act_err": max_act_err,
        "speedup_encode": t_py / max(1e-9, t_fast),
    }


def _sample_budget(rng: Random) -> ModifierBudget:
    u = rng.random()
    acc = 0.0
    for mode, w in zip(BUDGET_MODES, BUDGET_SAMPLE_WEIGHTS):
        acc += w
        if u <= acc:
            return ModifierBudget(*mode)
    return ModifierBudget(5, 15)


def _collate_menus(feats: list[dict[str, np.ndarray]], device: torch.device) -> dict[str, torch.Tensor]:
    """将不等长动作菜单列表打包成对齐 batch 张量。"""
    b = len(feats)
    max_p = max(int(f["pure_rows"].shape[0]) for f in feats)
    max_a = max(int(f["cond_actions"].shape[0]) for f in feats)
    pure_dim = int(feats[0]["pure_rows"].shape[1])

    pure_rows = np.zeros((b, max_p, pure_dim), dtype=np.float32)
    pure_mask = np.zeros((b, max_p), dtype=np.bool_)
    j2p = np.full((b, max_a), -1, dtype=np.int64)
    c_state = np.zeros((b, COND_STATE_DIM), dtype=np.float32)
    c_act = np.zeros((b, max_a, COND_ACTION_DIM), dtype=np.float32)
    a_mask = np.zeros((b, max_a), dtype=np.bool_)

    for i, f in enumerate(feats):
        np_len = f["pure_rows"].shape[0]
        na_len = f["cond_actions"].shape[0]
        pure_rows[i, :np_len] = f["pure_rows"]
        pure_mask[i, :np_len] = True
        j2p[i, :na_len] = f["joint_to_pure"]
        c_state[i] = f["cond_state"]
        c_act[i, :na_len] = f["cond_actions"]
        a_mask[i, :na_len] = True

    return {
        "pure_rows": torch.from_numpy(pure_rows).to(device, non_blocking=True),
        "pure_mask": torch.from_numpy(pure_mask).to(device, non_blocking=True),
        "joint_to_pure": torch.from_numpy(j2p).to(device, non_blocking=True),
        "cond_state": torch.from_numpy(c_state).to(device, non_blocking=True),
        "cond_actions": torch.from_numpy(c_act).to(device, non_blocking=True),
        "action_mask": torch.from_numpy(a_mask).to(device, non_blocking=True),
    }


@torch.inference_mode()
def _score_batch(
    model: ConditionedJointGradNet,
    feats: list[dict[str, np.ndarray]],
    device: torch.device,
    *,
    return_action_pgrad: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """批量前向推理，返回 (q [B, max_A], state_probs [B, 3])，可选附加 action_p_grad [B, max_A]。"""
    batch = _collate_menus(feats, device)
    out = model(
        batch["pure_rows"],
        batch["pure_mask"],
        batch["joint_to_pure"],
        batch["cond_state"],
        batch["cond_actions"],
        batch["action_mask"],
    )
    q = out["q"].masked_fill(~batch["action_mask"], -1e9).float().cpu().numpy()
    sp = out["state_probs"].float().cpu().numpy()
    if return_action_pgrad:
        apg = out["action_probs"][:, :, 0].masked_fill(~batch["action_mask"], 0.0).float().cpu().numpy()
        return q, sp, apg
    return q, sp


def _classify_branch_bucket(state, actions, feat: dict[str, np.ndarray]) -> tuple[str, float]:
    """将当前菜单划归分叉桶并打分，供分桶配额 CRN 采样使用。"""
    if len(actions) <= 1:
        return "OTHER", 0.0
    phase = state.core.phase
    if phase == "SHOP":
        has_note = any(a.kind == "BUY_NOTE" for a in actions)
        return "SHOP", (3.0 if has_note else 2.2)
    if phase == "EVENT":
        opts = {a.index for a in actions if a.kind == "EVENT_OPTION"}
        if opts & {10502, 10301, 10401} or any(10701 <= o <= 10808 for o in opts):
            return "EVENT", 2.6
        return "EVENT", 1.2
    if phase == "ENHANCE_PAGE":
        ca = feat["cond_actions"]
        if (ca[:, 19] > 0.5).any() or (ca[:, 26] > 0.05).any():
            return "ENHANCE_PAGE", 2.4
        return "ENHANCE_PAGE", 1.5
    if phase == "PAGE":
        ca = feat["cond_actions"]
        cs = feat["cond_state"]
        has_fatal_slot = bool(ca.shape[1] > 77 and (ca[:, 77] > 0.5).any())
        # v2/RSI: 中后期 (F12~F20) 含刷新选牌页归入 PAGE_LATE_REROLL，致命卡槽/F17~F20/临近商店安全线给更高优先级
        if state.core.floor >= 12 and any(a.kind == "REROLL" for a in actions):
            breaches_safe = bool((ca[:, 69] > 0.5).any() or (ca[:, 70] > 0.5).any())
            near_safe = bool(len(cs) > 156 and cs[156] < 0.2)
            if has_fatal_slot:
                prio = 3.6
            elif state.core.floor >= 17 and breaches_safe:
                prio = 3.4
            elif state.core.floor >= 17:
                prio = 3.2
            elif breaches_safe or near_safe:
                prio = 3.0
            else:
                prio = 2.4
            return "PAGE_LATE_REROLL", prio
        # 致命卡槽预警 / 必满 6 级 0->1 解锁 / 跨角色血包 -> 关键选牌桶
        if has_fatal_slot:
            return "PAGE_CRITICAL", 3.6
        if (ca[:, 19] > 0.5).any() or (ca[:, 26] > 0.05).any():
            return "PAGE_CRITICAL", 2.8
        # 常规/升级选牌页（含 must6 1->6 推进）
        prio = 1.8 if (ca[:, 16] > 0.5).any() else 1.2
        return "PAGE_REGULAR", prio
    return "OTHER", 0.5


def _select_bucketed_branches(
    branch_candidates: list[tuple],
    n_branches: int,
) -> tuple[list[tuple], dict[str, int]]:
    """按配额从各分叉桶抽取总计 n_branches 个菜单，某桶不足时按轮询补给其他桶。"""
    bucket_names = [name for name, _ in BRANCH_BUCKET_QUOTAS]
    counts_out = {name: 0 for name in bucket_names}
    if n_branches <= 0 or not branch_candidates:
        return [], counts_out

    grouped: dict[str, list] = {name: [] for name in bucket_names}
    grouped["OTHER"] = []
    for item in branch_candidates:
        bname = item[0] if item[0] in grouped else "OTHER"
        grouped[bname].append(item)
    for arr in grouped.values():
        arr.sort(key=lambda x: x[1], reverse=True)

    # 最大余数法分配整数配额，严格保证 sum(quotas) == n_branches
    raw = [(name, n_branches * frac) for name, frac in BRANCH_BUCKET_QUOTAS]
    quotas = {name: int(math.floor(val)) for name, val in raw}
    rem = n_branches - sum(quotas.values())
    if rem > 0:
        order = sorted(
            range(len(raw)),
            key=lambda idx: (raw[idx][1] - math.floor(raw[idx][1]), -idx),
            reverse=True,
        )
        for idx in order[:rem]:
            quotas[raw[idx][0]] += 1

    selected: list = []
    ptrs = {k: 0 for k in grouped}

    # 第一轮：按桶配额抽取
    for name in bucket_names:
        take = min(quotas[name], len(grouped[name]))
        if take > 0:
            selected.extend(grouped[name][:take])
            ptrs[name] = take
            counts_out[name] += take

    # 第二轮：某桶不足时，按轮询从剩余非空桶补齐
    rr_order = bucket_names + ["OTHER"]
    while len(selected) < n_branches:
        progressed = False
        for name in rr_order:
            arr = grouped[name]
            p = ptrs[name]
            if p < len(arr):
                selected.append(arr[p])
                ptrs[name] = p + 1
                if name in counts_out:
                    counts_out[name] += 1
                progressed = True
                if len(selected) >= n_branches:
                    break
        if not progressed:
            break

    return selected, counts_out


def _build_light_dust_task(rng: Random, rules, *, include_yemao: bool = True):
    """光尘沙任务采样：specialize 含夜猫咪 80 级 50 潜，balanced_refine 仅采纯一图流 69 级避免稀释通用。"""
    ensure_trainer_on_path()
    from stella.note_rules import NoteSetup

    guide = build_light_dust_guide_spec()
    # 60% 一图流实战 69 级，40% 夜猫咪 80 级冲 50 潜（且对每池洗牌防止槽位过拟合）
    if (not include_yemao) or rng.random() < 0.60:
        raw_pools = guide.pools
        tid = "light_dust_guide"
    else:
        _, raw_pools = preset_code_to_six_pools("AAAAogAAAHMAAABrzbADbYbFkAgMAGyQACQA")
        tid = "light_dust_yemao"
    pools = []
    for row in raw_pools:
        lst = list(row)
        rng.shuffle(lst)
        pools.append(tuple(lst))
    main_discs, aux_discs = rng.choice(guide.loadout_variants)
    setup = NoteSetup(
        tower=guide.tower,
        main_disc_ids=main_discs,
        auxiliary_discs=aux_discs,
        lead_element=guide.lead_element,
    )
    return tid, tuple(pools), setup, guide.objective


def _finish_episodes_batched(
    model: ConditionedJointGradNet,
    episodes: list,
    budgets: list[ModifierBudget],
    rules,
    device: torch.device,
    pure_legal_fn,
    *,
    epsilon: float = 0.0,
    temperature: float = 0.0,
    rng: Random | None = None,
    record_steps: bool = False,
) -> list[list[tuple[dict[str, np.ndarray], int, Any, float]]]:
    """同步批推演一批对局直到全部 END，返回可选的轨迹记录 [(feat, action_idx, snapshot_ep_or_None, priority), ...]。"""
    n = len(episodes)
    traces: list[list[tuple]] = [[] for _ in range(n)]
    active = [i for i in range(n) if not episodes[i].done]

    while active:
        # 先把所有只有 1 个合法动作的局面原地推过，减少无谓 GPU 调用
        need_eval = []
        for idx in active:
            ep = episodes[idx]
            while not ep.done and len(ep.actions) == 1:
                ep.step(ep.actions[0])
            if not ep.done:
                need_eval.append(idx)
        if not need_eval:
            break

        feats = [
            encode_joint_menu(
                episodes[i].state,
                episodes[i].actions,
                rules,
                budgets[i],
                pure_legal_actions_fn=pure_legal_fn,
            )
            for i in need_eval
        ]
        q_mat, _ = _score_batch(model, feats, device)

        next_active = []
        for row_i, ep_idx in enumerate(need_eval):
            ep = episodes[ep_idx]
            acts = ep.actions
            na = len(acts)
            q_vals = q_mat[row_i, :na]
            if rng is not None and epsilon > 0.0 and rng.random() < epsilon:
                chosen = rng.randrange(na)
            elif rng is not None and temperature > 1e-6:
                shifted = (q_vals - float(q_vals.max())) / temperature
                probs = np.exp(np.clip(shifted, -30.0, 0.0))
                probs = probs / max(1e-12, float(probs.sum()))
                u = rng.random()
                c = 0.0
                chosen = na - 1
                for j, p in enumerate(probs):
                    c += float(p)
                    if u <= c:
                        chosen = j
                        break
            else:
                chosen = int(np.argmax(q_vals))

            if record_steps:
                bucket, prio = _classify_branch_bucket(ep.state, acts, feats[row_i])
                # 仅以小概率克隆快照，控制内存占用；致命卡槽与中后期刷新/稀有关键桶提高采样率避免空桶
                if prio >= 3.5:
                    clone_p = 0.60
                elif bucket == "PAGE_LATE_REROLL":
                    clone_p = 0.45
                elif bucket in ("PAGE_CRITICAL", "ENHANCE_PAGE", "EVENT"):
                    clone_p = 0.35
                else:
                    clone_p = 0.22
                snap = ep.clone() if (prio >= 1.0 and rng is not None and rng.random() < clone_p) else None
                traces[ep_idx].append((feats[row_i], chosen, snap, bucket, prio, len(acts)))

            ep.step(acts[chosen])
            if not ep.done:
                next_active.append(ep_idx)
        active = next_active

    return traces


def _passes_exit_stage1_screen(g_mat: np.ndarray, r_mat: np.ndarray, greedy_a: int) -> bool:
    """Stage 1 快筛：是否存在任一非贪心候选满足初筛 (z_g>=1.1 | mean_dg>=0.08 | (mean_dg>=-1e-6 & z_r>=1.6 & mean_dr>=2.0))。"""
    na, m = g_mat.shape
    if na <= 1 or m <= 1:
        return False
    sqrt_m = math.sqrt(m)
    ga = min(max(0, int(greedy_a)), na - 1)
    for a_i in range(na):
        if a_i == ga:
            continue
        dg = g_mat[a_i] - g_mat[ga]
        dr = r_mat[a_i] - r_mat[ga]
        mean_dg = float(dg.mean())
        mean_dr = float(dr.mean())
        se_g = float(dg.std(ddof=1) / sqrt_m)
        se_r = float(dr.std(ddof=1) / sqrt_m)
        z_g = mean_dg / max(se_g, 0.04)
        z_r = mean_dr / max(se_r, 1.0)
        if z_g >= 1.1 or mean_dg >= 0.08 or (mean_dg >= -1e-6 and z_r >= 1.6 and mean_dr >= 2.0):
            return True
    return False


def _select_exit_override(
    g_mat: np.ndarray,
    r_mat: np.ndarray,
    greedy_a: int,
    *,
    dg_thresh: float = 0.08,
) -> tuple[bool, int, float]:
    """严格配对 z 检验：判定是否存在非贪心候选显著击败 greedy_a，返回 (is_override, expert_idx, expert_z)。"""
    na, m = g_mat.shape
    ga = min(max(0, int(greedy_a)), max(0, na - 1))
    if na <= 1 or m <= 1:
        return False, ga, 0.0
    sqrt_m = math.sqrt(m)
    best_ovr_a = ga
    best_ovr_key = (0.0, 0.0)
    best_ovr_z = 0.0
    for a_i in range(na):
        if a_i == ga:
            continue
        dg = g_mat[a_i] - g_mat[ga]
        dr = r_mat[a_i] - r_mat[ga]
        mean_dg = float(dg.mean())
        mean_dr = float(dr.mean())
        se_g = float(dg.std(ddof=1) / sqrt_m)
        se_r = float(dr.std(ddof=1) / sqrt_m)
        z_g = mean_dg / max(se_g, 0.04)
        z_r = mean_dr / max(se_r, 1.0)
        pass_g = (z_g >= 1.5 and mean_dg >= dg_thresh)
        pass_r = (mean_dg >= -1e-6 and z_r >= 2.0 and mean_dr >= 2.5)
        if pass_g or pass_r:
            z_eff = max(z_g if pass_g else 0.0, 0.75 * z_r if pass_r else 0.0)
            cand_key = (mean_dg, mean_dr)
            if cand_key > best_ovr_key:
                best_ovr_key = cand_key
                best_ovr_a = a_i
                best_ovr_z = z_eff
    if best_ovr_a != ga:
        return True, best_ovr_a, float(best_ovr_z)
    return False, ga, 0.0


def _worker_collect(args: tuple) -> dict[str, Any]:
    """独立子进程采样器：加载最新权重到 GPU，采集完整轨迹 + CRN 配对精标分叉菜单（支持两阶段 16->48 ExIt 精标）。"""
    (
        worker_id,
        stage,
        state_dict_path,
        model_kwargs,
        n_episodes,
        n_branches,
        branch_rollouts,
        sim_batch,
        epsilon,
        temperature,
        seed,
        device_str,
        use_smooth_train_obj,
        train_concerto_extra_w,
        rsi_mode,
        enable_regret_mining,
        use_fast_cpp,
    ) = args[:17]
    pure_exit_distill = bool(args[17]) if len(args) >= 18 else False
    confirm_rollouts = int(args[18]) if len(args) >= 19 else 48

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    ep_factory = _resolve_episode_factory(bool(use_fast_cpp))
    ensure_trainer_on_path()
    from integrated_r3.stella.environment import legal_actions as pure_legal_fn
    from stella.joint_current.world import JointWorld
    from stella.preset_catalogue import catalogue_presets

    device = torch.device(device_str)
    world = JointWorld()
    rules = world.config.rules
    catalogue = catalogue_presets()
    rng = Random(seed)

    # 加载当前 Actor 权重
    ckpt = torch.load(state_dict_path, map_location="cpu", weights_only=True)
    model = ConditionedJointGradNet.from_cadenza_ii(
        CADENZA_II_PT,
        device=device,
        width=model_kwargs["width"],
        state_blocks=model_kwargs["state_blocks"],
        action_blocks=model_kwargs["action_blocks"],
        freeze_pure=True,
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    mc_samples = []          # (feat, action_idx, R_target, [grad, must6, conc1])
    branch_candidates = []   # (bucket, prio, feat, cloned_ep, budget, obj_cfg, chosen)
    near_miss_eps = 0

    ep_done = 0
    while ep_done < n_episodes:
        cur_b = min(sim_batch, n_episodes - ep_done)
        eps = []
        budgets = []
        objs = []
        for _ in range(cur_b):
            ep_seed = rng.randrange(1, 2**62)
            budget = _sample_budget(rng)
            if stage == "specialize_light_dust":
                tid, pools, setup, base_obj = _build_light_dust_task(rng, rules, include_yemao=True)
            elif stage == "specialize_light_dust_guide":
                tid, pools, setup, base_obj = _build_light_dust_task(rng, rules, include_yemao=False)
            elif stage == "balanced_refine":
                if rng.random() < 0.30:
                    tid, pools, setup, base_obj = _build_light_dust_task(rng, rules, include_yemao=False)
                else:
                    tid, pools, setup = sample_universal_task(rng, catalogue, rules)
                    base_obj = DEFAULT_UNIVERSAL_OBJECTIVE
            else:
                tid, pools, setup = sample_universal_task(rng, catalogue, rules)
                base_obj = DEFAULT_UNIVERSAL_OBJECTIVE
            if rsi_mode:
                obj_cfg = make_rsi_training_objective(
                    base_obj,
                    concerto_extra_level=train_concerto_extra_w,
                )
            elif use_smooth_train_obj:
                obj_cfg = make_v2_training_objective(
                    base_obj,
                    concerto_extra_level=train_concerto_extra_w,
                    smooth_must6=6.0,
                    smooth_unlock=4.0,
                )
            else:
                obj_cfg = replace(base_obj, w_concerto_extra_level=float(train_concerto_extra_w))
            ep = ep_factory(pools, seed=ep_seed, setup=setup, name=tid, group=stage)
            eps.append(ep)
            budgets.append(budget)
            objs.append(obj_cfg)

        traces = _finish_episodes_batched(
            model,
            eps,
            budgets,
            rules,
            device,
            pure_legal_fn,
            epsilon=epsilon,
            temperature=temperature,
            rng=rng,
            record_steps=True,
        )

        # 结算终局并打包 MC 轨迹样本 + 候选分叉菜单（含自动化惜败局/后悔点优先级抬升）
        for ep, budget, obj_cfg, tr in zip(eps, budgets, objs, traces):
            ev = evaluate_terminal_state(
                ep.state.core.H,
                ep.state.core.pools,
                ep.state.notes,
                ep.state.setup.main_disc_ids,
                rules,
                budget,
                obj_cfg,
            )
            r_val = float(ev.tiered_reward)
            y_prob = np.array(
                [float(ev.mod_graduated), float(ev.mod_all_must6), float(ev.mod_all_concerto_lv1)],
                dtype=np.float32,
            )
            # 识别未毕业惜败局（差 <=2 个必满 6 未解锁 / F19-20 刷新 >=2 / 出现过致命卡槽菜单）
            must6_unacq = max(0, int(ev.raw_must6_total) - int(ev.mod_must6_unlocked))
            f19_20_rerolls = sum(
                1
                for f_s, ch_s, *_ in tr
                if f_s["cond_state"][127] > 0.5 and f_s["cond_actions"][ch_s, 1] > 0.5
            )
            had_fatal_slot = any(
                f_s["cond_actions"].shape[1] > 77 and (f_s["cond_actions"][:, 77] > 0.5).any()
                for f_s, *_ in tr
            )
            is_near_miss = (not ev.mod_graduated) and (
                must6_unacq <= 2 or f19_20_rerolls >= 2 or had_fatal_slot
            )
            if is_near_miss:
                near_miss_eps += 1

            # 每局均匀抽最多 16 步进 MC 池，防止单局相关性过高；所有赢局与败局公平参与 6 桶竞争（杜绝败局单边选择偏差）
            step_stride = max(1, len(tr) // 16)
            for s_idx, (feat, chosen, snap, bucket, prio, na) in enumerate(tr):
                if s_idx % step_stride == 0 or prio >= 2.2:
                    mc_samples.append((feat, chosen, r_val, y_prob))
                if snap is not None:
                    eff_prio = prio + rng.random() * 0.5
                    branch_candidates.append((bucket, eff_prio, feat, snap, budget, obj_cfg, int(chosen)))
        ep_done += cur_b

    # 按分桶配额精选 n_branches 个高价值分叉菜单，执行 CRN 同种子配对续局！
    selected, bucket_counts = _select_bucketed_branches(branch_candidates, n_branches)
    branch_samples = []
    high_regret_cnt = 0
    stage2_confirmed_cnt = 0
    exit_expert_cnt = 0
    exit_override_cnt = 0
    regret_vals: list[float] = []

    if selected and branch_rollouts > 0:
        # 一次性把所有分叉动作克隆展开，分块做 GPU 批推演（速度极快！）
        roll_eps = []
        roll_budgets = []
        roll_objs = []
        roll_meta = []  # (branch_idx, action_idx)
        branch_meta_info = []  # (feat, num_actions, chosen_action_idx)

        for b_idx, item in enumerate(selected):
            _bucket, _prio, feat, snap, budget, obj_cfg = item[:6]
            a_taken = int(item[6]) if len(item) >= 7 else 0
            acts = snap.actions
            na = len(acts)
            branch_meta_info.append((feat, na, a_taken))
            # 为该菜单的 M 条续局生成共享随机种子（CRN 核心：所有动作面对相同未来掉率与抽卡！）
            shared_seeds = [rng.randrange(1, 2**62) for _ in range(branch_rollouts)]
            for a_idx, act in enumerate(acts):
                for m_idx in range(branch_rollouts):
                    c_ep = snap.clone()
                    # 覆写克隆体 RNG 种子实现 Common Random Numbers
                    c_ep._rng = Random(shared_seeds[m_idx])
                    c_ep._note_rng = Random(shared_seeds[m_idx] ^ 0x9E3779B97F4A7C15)
                    c_ep.step(act)
                    roll_eps.append(c_ep)
                    roll_budgets.append(budget)
                    roll_objs.append(obj_cfg)
                    roll_meta.append((b_idx, a_idx, m_idx))

        # 分 chunk 批推演（greedy 策略估算精确续局期望）
        chunk_sz = max(sim_batch * 2, 128)
        for st in range(0, len(roll_eps), chunk_sz):
            ed = min(len(roll_eps), st + chunk_sz)
            _finish_episodes_batched(
                model,
                roll_eps[st:ed],
                roll_budgets[st:ed],
                rules,
                device,
                pure_legal_fn,
                epsilon=0.0,
                temperature=0.0,
                rng=None,
                record_steps=False,
            )

        # 聚合每个分叉菜单的精确动作均值 R_bar、概率均值 P_bar 及配对毕业/奖励矩阵（用于显著性后悔检验与 ExIt 老师蒸馏）
        b_sums_r = [np.zeros(na, dtype=np.float64) for _, na, _ in branch_meta_info]
        b_sums_p = [np.zeros((na, 3), dtype=np.float64) for _, na, _ in branch_meta_info]
        b_cnts = [np.zeros(na, dtype=np.int64) for _, na, _ in branch_meta_info]
        b_grad_mat = [np.zeros((na, branch_rollouts), dtype=np.float32) for _, na, _ in branch_meta_info]
        b_rew_mat = [np.zeros((na, branch_rollouts), dtype=np.float32) for _, na, _ in branch_meta_info]

        for ep, budget, obj_cfg, (b_idx, a_idx, m_idx) in zip(roll_eps, roll_budgets, roll_objs, roll_meta):
            ev = evaluate_terminal_state(
                ep.state.core.H,
                ep.state.core.pools,
                ep.state.notes,
                ep.state.setup.main_disc_ids,
                rules,
                budget,
                obj_cfg,
            )
            g_val = float(ev.mod_graduated)
            r_ev = float(ev.tiered_reward)
            b_sums_r[b_idx][a_idx] += r_ev
            b_sums_p[b_idx][a_idx, 0] += g_val
            b_sums_p[b_idx][a_idx, 1] += float(ev.mod_all_must6)
            b_sums_p[b_idx][a_idx, 2] += float(ev.mod_all_concerto_lv1)
            b_cnts[b_idx][a_idx] += 1
            b_grad_mat[b_idx][a_idx, m_idx] = g_val
            b_rew_mat[b_idx][a_idx, m_idx] = r_ev

        # 用当前 actor(best_path) 一次性算出入选分叉菜单的参考优势 adv_ref 与贪心动作 greedy_idx
        adv_ref_list: list[np.ndarray] = []
        greedy_idx_list: list[int] = []
        ref_chunk = max(sim_batch, 64)
        with torch.inference_mode():
            for st in range(0, len(branch_meta_info), ref_chunk):
                ed = min(len(branch_meta_info), st + ref_chunk)
                sub_feats = [branch_meta_info[k][0] for k in range(st, ed)]
                ref_batch = _collate_menus(sub_feats, device)
                ref_out = model(
                    ref_batch["pure_rows"],
                    ref_batch["pure_mask"],
                    ref_batch["joint_to_pure"],
                    ref_batch["cond_state"],
                    ref_batch["cond_actions"],
                    ref_batch["action_mask"],
                )
                ref_np = ref_out["adv_delta"].float().cpu().numpy()
                q_np = ref_out["q"].float().cpu().numpy()
                for local_i, k in enumerate(range(st, ed)):
                    na_k = branch_meta_info[k][1]
                    adv_ref_list.append(ref_np[local_i, :na_k].astype(np.float32).copy())
                    greedy_idx_list.append(int(np.argmax(q_np[local_i, :na_k])) if na_k > 0 else 0)

        # Stage 2 高精度精标（pure_exit_distill）：凡 Stage 1 存在初筛通过的候选覆写菜单，补跑独立 CRN 续局至 confirm_rollouts (如 16 -> 48)
        extra_m = int(confirm_rollouts) - int(branch_rollouts)
        if pure_exit_distill and extra_m > 0 and branch_rollouts > 1:
            stage2_indices = [
                b_idx
                for b_idx, (_feat, na, _a_taken) in enumerate(branch_meta_info)
                if na > 1 and _passes_exit_stage1_screen(b_grad_mat[b_idx], b_rew_mat[b_idx], greedy_idx_list[b_idx])
            ]
            stage2_confirmed_cnt = len(stage2_indices)
            if stage2_indices:
                s2_eps = []
                s2_budgets = []
                s2_objs = []
                s2_meta = []  # (local_pos, b_idx, a_idx, extra_idx)
                s2_g_extra = [np.zeros((branch_meta_info[bi][1], extra_m), dtype=np.float32) for bi in stage2_indices]
                s2_r_extra = [np.zeros((branch_meta_info[bi][1], extra_m), dtype=np.float32) for bi in stage2_indices]
                for loc_i, b_idx in enumerate(stage2_indices):
                    _bucket, _prio, _feat, snap, budget, obj_cfg = selected[b_idx][:6]
                    acts = snap.actions
                    shared_seeds2 = [rng.randrange(1, 2**62) for _ in range(extra_m)]
                    for a_idx, act in enumerate(acts):
                        for ex_i in range(extra_m):
                            c_ep = snap.clone()
                            c_ep._rng = Random(shared_seeds2[ex_i])
                            c_ep._note_rng = Random(shared_seeds2[ex_i] ^ 0x9E3779B97F4A7C15)
                            c_ep.step(act)
                            s2_eps.append(c_ep)
                            s2_budgets.append(budget)
                            s2_objs.append(obj_cfg)
                            s2_meta.append((loc_i, b_idx, a_idx, ex_i))
                for st in range(0, len(s2_eps), chunk_sz):
                    ed = min(len(s2_eps), st + chunk_sz)
                    _finish_episodes_batched(
                        model,
                        s2_eps[st:ed],
                        s2_budgets[st:ed],
                        rules,
                        device,
                        pure_legal_fn,
                        epsilon=0.0,
                        temperature=0.0,
                        rng=None,
                        record_steps=False,
                    )
                for ep, budget, obj_cfg, (loc_i, b_idx, a_idx, ex_i) in zip(s2_eps, s2_budgets, s2_objs, s2_meta):
                    ev = evaluate_terminal_state(
                        ep.state.core.H,
                        ep.state.core.pools,
                        ep.state.notes,
                        ep.state.setup.main_disc_ids,
                        rules,
                        budget,
                        obj_cfg,
                    )
                    g_val = float(ev.mod_graduated)
                    r_ev = float(ev.tiered_reward)
                    b_sums_r[b_idx][a_idx] += r_ev
                    b_sums_p[b_idx][a_idx, 0] += g_val
                    b_sums_p[b_idx][a_idx, 1] += float(ev.mod_all_must6)
                    b_sums_p[b_idx][a_idx, 2] += float(ev.mod_all_concerto_lv1)
                    b_cnts[b_idx][a_idx] += 1
                    s2_g_extra[loc_i][a_idx, ex_i] = g_val
                    s2_r_extra[loc_i][a_idx, ex_i] = r_ev
                for loc_i, b_idx in enumerate(stage2_indices):
                    b_grad_mat[b_idx] = np.concatenate([b_grad_mat[b_idx], s2_g_extra[loc_i]], axis=1)
                    b_rew_mat[b_idx] = np.concatenate([b_rew_mat[b_idx], s2_r_extra[loc_i]], axis=1)

        for b_idx, (feat, na, a_taken) in enumerate(branch_meta_info):
            cnt = np.maximum(b_cnts[b_idx], 1)
            r_mean = (b_sums_r[b_idx] / cnt).astype(np.float32)
            p_mean = (b_sums_p[b_idx] / cnt[:, None]).astype(np.float32)
            p_grad_bar = p_mean[:, 0]
            safe_taken = min(max(0, a_taken), max(0, na - 1))
            best_a = int(np.argmax(p_grad_bar)) if na > 0 else 0
            regret = max(0.0, float(p_grad_bar[best_a] - p_grad_bar[safe_taken])) if na > 0 else 0.0
            regret_vals.append(regret)
            m_eff = int(b_grad_mat[b_idx].shape[1]) if na > 0 else 0
            # 配对统计显著性门控：仅对 z_regret >= 1.5 且 regret >= 0.12 的真实致命失误提权，绝不放大噪声菜单！
            if enable_regret_mining and na > 1 and best_a != safe_taken and regret >= 0.12 and m_eff > 1:
                diff_g = b_grad_mat[b_idx][best_a] - b_grad_mat[b_idx][safe_taken]
                se_paired = float(diff_g.std(ddof=1) / math.sqrt(len(diff_g)))
                z_regret = regret / max(se_paired, 0.04)
                if z_regret >= 1.5:
                    sample_w = float(min(2.0, 1.0 + 2.5 * regret))
                    high_regret_cnt += 1
                else:
                    sample_w = 1.0
            else:
                sample_w = 1.0

            # 真·ExIt 专家老师筛选：与 ceiling_probe 同口径配对 z 检验选出专家动作 expert_idx、显著性 expert_z 及是否覆写 is_override
            greedy_a = min(max(0, greedy_idx_list[b_idx]), max(0, na - 1))
            is_override, expert_idx, expert_z = _select_exit_override(
                b_grad_mat[b_idx],
                b_rew_mat[b_idx],
                greedy_a,
                dg_thresh=(0.08 if pure_exit_distill else 0.10),
            )
            if is_override:
                exit_expert_cnt += 1
                exit_override_cnt += 1
            elif (not pure_exit_distill) and na > 1 and m_eff > 1:
                # 兼容旧模式：若无候选显著击败贪心，检查贪心是否相对最强次优动作达到同等显著优势
                g_mat = b_grad_mat[b_idx]
                r_mat = b_rew_mat[b_idx]
                sqrt_m = math.sqrt(m_eff)
                ru_a = max(
                    (a_i for a_i in range(na) if a_i != greedy_a),
                    key=lambda a_i: (float(p_grad_bar[a_i]), float(r_mean[a_i])),
                )
                dg = g_mat[greedy_a] - g_mat[ru_a]
                dr = r_mat[greedy_a] - r_mat[ru_a]
                mean_dg = float(dg.mean())
                mean_dr = float(dr.mean())
                se_g = float(dg.std(ddof=1) / sqrt_m)
                se_r = float(dr.std(ddof=1) / sqrt_m)
                z_g = mean_dg / max(se_g, 0.04)
                z_r = mean_dr / max(se_r, 1.0)
                pass_g = (z_g >= 1.5 and mean_dg >= 0.10)
                pass_r = (mean_dg >= -1e-6 and z_r >= 2.0)
                if pass_g or pass_r:
                    expert_idx = greedy_a
                    expert_z = float(max(z_g if pass_g else 0.0, 0.75 * z_r if pass_r else 0.0))
                    exit_expert_cnt += 1

            branch_samples.append(
                (feat, r_mean, p_mean, adv_ref_list[b_idx], sample_w, expert_idx, expert_z, is_override, greedy_a)
            )

    return {
        "worker_id": worker_id,
        "mc_samples": mc_samples,
        "branch_samples": branch_samples,
        "branch_bucket_counts": bucket_counts,
        "near_miss_eps": near_miss_eps,
        "high_regret_branches": high_regret_cnt,
        "stage2_confirmed_branches": stage2_confirmed_cnt,
        "exit_expert_branches": exit_expert_cnt,
        "exit_override_branches": exit_override_cnt,
        "avg_regret": float(np.mean(regret_vals)) if regret_vals else 0.0,
    }


@torch.inference_mode()
def evaluate_model_on_val(
    model: ConditionedJointGradNet,
    device: torch.device,
    *,
    stage: str,
    val_games: int = 64,
    seed_base: int = 2026990000,
    use_fast_cpp: bool = True,
    promote_metric: str = "composite",
    sweep_grad_weights: tuple[float, ...] = (0.0, 0.15, 0.30, 0.50),
) -> dict[str, Any]:
    """在固定独立未见验证种子上评测模型（覆盖 0/0 裸凹与 5/15 双道具 + 早退概率校准 Brier Score + 毕业概率混合权重扫描）。"""
    validate_val_seed_base(seed_base)
    ep_factory = _resolve_episode_factory(bool(use_fast_cpp))
    ensure_trainer_on_path()
    from integrated_r3.stella.environment import legal_actions as pure_legal_fn
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    model.eval()
    world = JointWorld()
    rules = world.config.rules
    meta32 = load_meta_32_presets()
    guide = build_light_dust_guide_spec()

    def eval_suite(
        tasks: list[tuple[str, tuple, Any, TieredObjectiveConfig]],
        mode: tuple[int, int],
        *,
        prefer_grad_prob_weight: float = 0.0,
    ) -> dict:
        budget = ModifierBudget(*mode)
        eps = [
            ep_factory(pools, seed=seed_base + i, setup=setup, name=tid, group="val")
            for i, (tid, pools, setup, _) in enumerate(tasks)
        ]
        # 记录第 10~13 层的状态早退概率预测，用于检验概率校准误差 (Brier Score)
        mid_probs = [None] * len(eps)
        active = list(range(len(eps)))
        w_pg = float(prefer_grad_prob_weight)
        while active:
            need = []
            for idx in active:
                ep = eps[idx]
                while not ep.done and len(ep.actions) == 1:
                    ep.step(ep.actions[0])
                if not ep.done:
                    need.append(idx)
            if not need:
                break
            feats = [
                encode_joint_menu(eps[i].state, eps[i].actions, rules, budget, pure_legal_actions_fn=pure_legal_fn)
                for i in need
            ]
            if w_pg > 0.0:
                q_mat, sp_mat, apg_mat = _score_batch(model, feats, device, return_action_pgrad=True)
            else:
                q_mat, sp_mat = _score_batch(model, feats, device, return_action_pgrad=False)
                apg_mat = None
            next_active = []
            for row_i, ep_idx in enumerate(need):
                ep = eps[ep_idx]
                if mid_probs[ep_idx] is None and ep.state.core.floor >= 11:
                    mid_probs[ep_idx] = sp_mat[row_i].copy()
                na = len(ep.actions)
                if w_pg > 0.0 and apg_mat is not None:
                    scores = q_mat[row_i, :na] + w_pg * (apg_mat[row_i, :na] * 50.0)
                    chosen = int(np.argmax(scores))
                else:
                    chosen = int(np.argmax(q_mat[row_i, :na]))
                ep.step(ep.actions[chosen])
                if not ep.done:
                    next_active.append(ep_idx)
            active = next_active

        evs = [
            evaluate_terminal_state(
                ep.state.core.H,
                ep.state.core.pools,
                ep.state.notes,
                ep.state.setup.main_disc_ids,
                rules,
                budget,
                tasks[i][3],
            )
            for i, ep in enumerate(eps)
        ]
        n = max(1, len(evs))
        brier_g = []
        for p, ev in zip(mid_probs, evs):
            if p is not None:
                brier_g.append((float(p[0]) - float(ev.mod_graduated)) ** 2)
        return {
            "games": len(evs),
            "graduated_rate": sum(e.mod_graduated for e in evs) / n,
            "all_must6_rate": sum(e.mod_all_must6 for e in evs) / n,
            "must6_all_unlocked_rate": sum((e.mod_must6_unlocked == e.raw_must6_total) for e in evs) / n,
            "all_concerto_lv1_rate": sum(e.mod_all_concerto_lv1 for e in evs) / n,
            "avg_concerto_level_sum": sum(e.mod_concerto_level_sum for e in evs) / n,
            "avg_pot_effective": sum(e.mod_potential_effective for e in evs) / n,
            "avg_tiered_reward": sum(e.tiered_reward for e in evs) / n,
            "mid_grad_brier": float(np.mean(brier_g)) if brier_g else 0.0,
        }

    # 构造固定未见验证任务：
    # 1) 光尘沙一图流（固定 4 套主秘纹轮转）
    ld_tasks = []
    for i in range(val_games):
        main_d, aux_d = guide.loadout_variants[i % len(guide.loadout_variants)]
        setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
        ld_tasks.append((guide.team_id, guide.pools, setup, guide.objective))

    out: dict[str, Any] = {
        "light_dust_pot5_note15": eval_suite(ld_tasks, (5, 15)),
        "light_dust_pot0_note0": eval_suite(ld_tasks, (0, 0)),
    }

    if stage in ("universal", "balanced_refine"):
        # 2) 六属性 32 套顶配全覆盖验证集
        m32_tasks = []
        for i in range(val_games):
            m = meta32[i % len(meta32)]
            setup = draw_setup_for_element(
                seed_base + 50000 + i, m.tower, m.lead_element, rules, disc_eet=m.element_eet
            )
            m32_tasks.append((m.team_id, m.pools, setup, DEFAULT_UNIVERSAL_OBJECTIVE))
        out["meta32_pot5_note15"] = eval_suite(m32_tasks, (5, 15))
        out["meta32_pot0_note0"] = eval_suite(m32_tasks, (0, 0))
    else:
        # 阶段 2 同时评测夜猫咪 80 级 50 潜版光尘沙
        _, ym_pools = preset_code_to_six_pools("AAAAogAAAHMAAABrzbADbYbFkAgMAGyQACQA")
        ym_tasks = []
        for i in range(val_games):
            main_d, aux_d = guide.loadout_variants[i % len(guide.loadout_variants)]
            setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
            ym_tasks.append(("light_dust_yemao", ym_pools, setup, guide.objective))
        out["light_dust_yemao_pot5_note15"] = eval_suite(ym_tasks, (5, 15))

    # 3) 验证期自动扫描 prefer_grad_prob_weight ∈ (0.0, 0.15, 0.30, 0.50)（与 export_maa.py L924 同公式）
    if sweep_grad_weights:
        sweep_res: dict[str, dict[str, float]] = {}
        for w_val in sweep_grad_weights:
            key = f"{float(w_val):.2f}"
            if abs(float(w_val)) < 1e-9:
                r_sw = out["light_dust_pot5_note15"]
            else:
                r_sw = eval_suite(ld_tasks, (5, 15), prefer_grad_prob_weight=float(w_val))
            sweep_res[key] = {
                "graduated_rate": float(r_sw["graduated_rate"]),
                "all_must6_rate": float(r_sw["all_must6_rate"]),
                "all_concerto_lv1_rate": float(r_sw["all_concerto_lv1_rate"]),
                "avg_tiered_reward": float(r_sw["avg_tiered_reward"]),
            }
        out["grad_prob_weight_sweep"] = sweep_res

    # 综合晋级指标：支持 composite（原 v1/v2 分层总分）与 grad_first（毕业率优先加权）
    if stage in ("universal", "balanced_refine"):
        composite = (
            0.42 * out["meta32_pot5_note15"]["avg_tiered_reward"]
            + 0.23 * out["meta32_pot0_note0"]["avg_tiered_reward"]
            + 0.23 * out["light_dust_pot5_note15"]["avg_tiered_reward"]
            + 0.12 * out["light_dust_pot0_note0"]["avg_tiered_reward"]
        )
        grad_weighted = (
            0.50 * out["meta32_pot5_note15"]["graduated_rate"]
            + 0.15 * out["meta32_pot0_note0"]["graduated_rate"]
            + 0.28 * out["light_dust_pot5_note15"]["graduated_rate"]
            + 0.07 * out["light_dust_pot0_note0"]["graduated_rate"]
        )
    elif stage == "specialize_light_dust_guide":
        composite = (
            0.75 * out["light_dust_pot5_note15"]["avg_tiered_reward"]
            + 0.15 * out["light_dust_pot0_note0"]["avg_tiered_reward"]
            + 0.10 * out["light_dust_yemao_pot5_note15"]["avg_tiered_reward"]
        )
        grad_weighted = (
            0.85 * out["light_dust_pot5_note15"]["graduated_rate"]
            + 0.10 * out["light_dust_pot0_note0"]["graduated_rate"]
            + 0.05 * out["light_dust_yemao_pot5_note15"]["graduated_rate"]
        )
    else:
        composite = (
            0.55 * out["light_dust_pot5_note15"]["avg_tiered_reward"]
            + 0.20 * out["light_dust_pot0_note0"]["avg_tiered_reward"]
            + 0.25 * out["light_dust_yemao_pot5_note15"]["avg_tiered_reward"]
        )
        grad_weighted = (
            0.60 * out["light_dust_pot5_note15"]["graduated_rate"]
            + 0.10 * out["light_dust_pot0_note0"]["graduated_rate"]
            + 0.30 * out["light_dust_yemao_pot5_note15"]["graduated_rate"]
        )
    grad_first_score = 100.0 * grad_weighted + 0.25 * composite
    out["composite_score"] = float(composite)
    out["grad_first_score"] = float(grad_first_score)
    out["promote_metric"] = str(promote_metric)
    out["promotion_score"] = float(grad_first_score if promote_metric == "grad_first" else composite)
    return out


@torch.inference_mode()
def run_ceiling_probe(
    model: ConditionedJointGradNet,
    device: torch.device,
    *,
    games: int,
    seed_base: int = 2026990000,
    rollouts_per_action: int = 32,
    sim_batch: int = 128,
    use_fast_cpp: bool = True,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """经验 Bayes 理论上限探测器：在非盲测种子上用在线 CRN 续局搜索实测 light_dust_guide (5/15) 毕业率上限。"""
    validate_val_seed_base(seed_base)
    ep_factory = _resolve_episode_factory(bool(use_fast_cpp))
    ensure_trainer_on_path()
    from integrated_r3.stella.environment import legal_actions as pure_legal_fn
    from stella.joint_current.world import JointWorld
    from stella.note_rules import NoteSetup

    t0 = time.perf_counter()
    model.eval()
    world = JointWorld()
    rules = world.config.rules
    guide = build_light_dust_guide_spec()
    budget = ModifierBudget(5, 15)
    m_roll = max(4, int(rollouts_per_action))

    tasks = []
    for i in range(int(games)):
        main_d, aux_d = guide.loadout_variants[i % len(guide.loadout_variants)]
        setup = NoteSetup(tower=guide.tower, main_disc_ids=main_d, auxiliary_discs=aux_d, lead_element=guide.lead_element)
        tasks.append((guide.team_id, guide.pools, setup, guide.objective))

    # 1. 同种子零搜索贪婪基线
    greedy_eps = [
        ep_factory(pools, seed=seed_base + i, setup=setup, name=tid, group="ceiling_greedy")
        for i, (tid, pools, setup, _) in enumerate(tasks)
    ]
    _finish_episodes_batched(
        model, greedy_eps, [budget] * len(greedy_eps), rules, device, pure_legal_fn,
        epsilon=0.0, temperature=0.0, rng=None, record_steps=False,
    )
    greedy_evs = [
        evaluate_terminal_state(
            ep.state.core.H, ep.state.core.pools, ep.state.notes,
            ep.state.setup.main_disc_ids, rules, budget, tasks[i][3],
        )
        for i, ep in enumerate(greedy_eps)
    ]

    # 2. 逐步配对显著性门控在线 CRN 搜索（仅当候选相对 greedy 达到统计显著优势才覆写，彻底杜绝赢家诅咒与 REROLL 死循环）
    search_evs = []
    probe_rng = Random(seed_base ^ 0x5A17C3E9)
    total_search_steps = 0
    override_steps = 0
    for i, (tid, pools, setup, obj_cfg) in enumerate(tasks):
        ep = ep_factory(pools, seed=seed_base + i, setup=setup, name=tid, group="ceiling_search")
        while not ep.done:
            if len(ep.actions) == 1:
                ep.step(ep.actions[0])
                continue
            acts = ep.actions
            na = len(acts)
            feat = encode_joint_menu(ep.state, acts, rules, budget, pure_legal_actions_fn=pure_legal_fn)
            q_mat, _ = _score_batch(model, [feat], device)
            greedy_a = int(np.argmax(q_mat[0, :na]))

            shared_seeds = [probe_rng.randrange(1, 2**62) for _ in range(m_roll)]
            roll_eps = []
            roll_meta_am = []
            for a_idx, act in enumerate(acts):
                for m_idx in range(m_roll):
                    c_ep = ep.clone()
                    c_ep._rng = Random(shared_seeds[m_idx])
                    c_ep._note_rng = Random(shared_seeds[m_idx] ^ 0x9E3779B97F4A7C15)
                    c_ep.step(act)
                    roll_eps.append(c_ep)
                    roll_meta_am.append((a_idx, m_idx))

            chunk_sz = max(sim_batch * 2, 128)
            for st in range(0, len(roll_eps), chunk_sz):
                ed = min(len(roll_eps), st + chunk_sz)
                _finish_episodes_batched(
                    model, roll_eps[st:ed], [budget] * (ed - st), rules, device, pure_legal_fn,
                    epsilon=0.0, temperature=0.0, rng=None, record_steps=False,
                )

            g_mat = np.zeros((na, m_roll), dtype=np.float64)
            r_mat = np.zeros((na, m_roll), dtype=np.float64)
            for c_ep, (a_idx, m_idx) in zip(roll_eps, roll_meta_am):
                ev = evaluate_terminal_state(
                    c_ep.state.core.H, c_ep.state.core.pools, c_ep.state.notes,
                    c_ep.state.setup.main_disc_ids, rules, budget, obj_cfg,
                )
                g_mat[a_idx, m_idx] = float(ev.mod_graduated)
                r_mat[a_idx, m_idx] = float(ev.tiered_reward)

            best_a = greedy_a
            best_key = (-1.0, -1.0, -1e9)
            for a_idx in range(na):
                if a_idx == greedy_a:
                    continue
                dg = g_mat[a_idx] - g_mat[greedy_a]
                dr = r_mat[a_idx] - r_mat[greedy_a]
                mean_dg = float(dg.mean())
                mean_dr = float(dr.mean())
                se_g = float(dg.std(ddof=1) / math.sqrt(m_roll)) if m_roll > 1 else 1.0
                se_r = float(dr.std(ddof=1) / math.sqrt(m_roll)) if m_roll > 1 else 1.0
                z_g = mean_dg / max(se_g, 1e-6)
                z_r = mean_dr / max(se_r, 1e-6)
                eligible = (z_g >= 1.5 and mean_dg >= 0.10) or (mean_dg >= -1e-6 and z_r >= 2.0)
                if eligible:
                    cand_key = (mean_dg, z_g, mean_dr)
                    if cand_key > best_key:
                        best_key = cand_key
                        best_a = a_idx
            if best_a != greedy_a:
                override_steps += 1
            ep.step(acts[best_a])
            total_search_steps += 1

        search_evs.append(
            evaluate_terminal_state(
                ep.state.core.H, ep.state.core.pools, ep.state.notes,
                ep.state.setup.main_disc_ids, rules, budget, obj_cfg,
            )
        )

    def _summarize(evs_list) -> dict[str, float]:
        n = max(1, len(evs_list))
        return {
            "games": len(evs_list),
            "graduated_rate": sum(e.mod_graduated for e in evs_list) / n,
            "all_must6_rate": sum(e.mod_all_must6 for e in evs_list) / n,
            "must6_all_unlocked_rate": sum((e.mod_must6_unlocked == e.raw_must6_total) for e in evs_list) / n,
            "all_concerto_lv1_rate": sum(e.mod_all_concerto_lv1 for e in evs_list) / n,
            "avg_tiered_reward": sum(e.tiered_reward for e in evs_list) / n,
        }

    g_sum = _summarize(greedy_evs)
    s_sum = _summarize(search_evs)
    report = {
        "suite": "light_dust_pot5_note15",
        "games": int(games),
        "seed_base": int(seed_base),
        "rollouts_per_action": m_roll,
        "total_search_steps": total_search_steps,
        "override_steps": override_steps,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "greedy_baseline": g_sum,
        "online_crn_search": s_sum,
        "delta_grad": round(s_sum["graduated_rate"] - g_sum["graduated_rate"], 6),
        "delta_reward": round(s_sum["avg_tiered_reward"] - g_sum["avg_tiered_reward"], 4),
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _train_step_updates(
    model: ConditionedJointGradNet,
    optimizer: torch.optim.Optimizer,
    mc_pool: list,
    branch_pool: list,
    device: torch.device,
    *,
    steps: int,
    batch_size: int,
    rng: Random,
    prox_reg: float = 0.035,
    reg_pure: float = 0.004,
    reg_note: float = 0.0008,
    pure_ref: dict[str, torch.Tensor] | None = None,
    pure_anchor_reg: float = 10.0,
    eff_pure_lr: float | None = None,
    pure_exit_distill: bool = False,
    ref_model: ConditionedJointGradNet | None = None,
    exit_margin_weight: float = 0.5,
) -> dict[str, float]:
    """混合经验池监督更新：Dueling 绝对基线/配对优势解耦回归 + 梯度截断与独立裁剪 + 解耦 L2-SP 锚定 + 无偏早退概率 BCE。"""
    model.train()
    pure_id_set = {id(p) for p in model.pure_core.parameters()}
    pure_params = [p for p in model.pure_core.parameters() if p.requires_grad]
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in pure_id_set]
    pure_unfrozen = bool(pure_params)
    if not pure_unfrozen:
        model.pure_core.eval()
    if not any(p.requires_grad for p in model.tail_action.parameters()):
        model.tail_action.eval()

    anchor_lr = eff_pure_lr
    if anchor_lr is None and pure_unfrozen:
        first_pure_id = id(pure_params[0])
        for grp in optimizer.param_groups:
            if any(id(p) == first_pure_id for p in grp["params"]):
                anchor_lr = float(grp.get("lr", 0.0))
                break
        if anchor_lr is None:
            anchor_lr = 0.0
    anchor_lr = float(anchor_lr or 0.0)

    logs = {
        "loss_total": 0.0,
        "loss_branch_val": 0.0,
        "loss_branch_pair": 0.0,
        "loss_p_grad_pair": 0.0,
        "loss_exit": 0.0,
        "loss_exit_margin": 0.0,
        "loss_anchor_keep": 0.0,
        "loss_anchor_other": 0.0,
        "loss_policy_total": 0.0,
        "loss_prox": 0.0,
        "loss_adv_reg": 0.0,
        "loss_prob": 0.0,
        "loss_pure_anchor": 0.0,
        "loss_mc": 0.0,
    }
    if not mc_pool and not branch_pool:
        return logs

    ovr_pool = [x for x in branch_pool if len(x) >= 9 and bool(x[7])] if (pure_exit_distill and branch_pool) else []
    keep_pool = [x for x in branch_pool if not (len(x) >= 9 and bool(x[7]))] if (pure_exit_distill and branch_pool) else []

    branch_steps = 0
    if branch_pool:
        nb_est = max(1, min(batch_size // 2 if mc_pool else batch_size, len(branch_pool)))
        if pure_exit_distill:
            # 按 ovr_pool 规模封顶约 6 epoch（16~32 步甜区），防 50/50 平衡抽样把少量覆写菜单过拟合 40 epoch！
            if ovr_pool:
                branch_steps = min(steps, max(16, int(6.0 * len(ovr_pool) / max(1, nb_est // 2))))
            else:
                branch_steps = min(steps, 8)
        else:
            branch_steps = min(steps, max(16, int(3.0 * len(branch_pool) / nb_est)))
    # 当存在 branch_pool 时，将总更新步数严格锚定在 branch_steps，彻底消除早轮数百步纯 MC 空转拉偏 root_norm -> action_in 对齐
    effective_steps = branch_steps if branch_pool else steps

    for step_i in range(effective_steps):
        optimizer.zero_grad(set_to_none=True)
        total_loss = torch.zeros((), device=device)
        did_branch_step = bool(branch_pool and step_i < branch_steps)

        # 1. CRN 分叉精标菜单批更新（限制每轮最多 ~3 个 epoch 防止小样本过拟合！）
        if did_branch_step:
            nb = max(1, min(batch_size // 2 if mc_pool else batch_size, len(branch_pool)))
            if pure_exit_distill and ovr_pool and keep_pool and nb >= 2:
                # 50% 覆写菜单 + 50% 非覆写硬锚菜单平衡抽样，保持每步信噪比恒定
                n_ovr = nb // 2
                n_keep = nb - n_ovr
                chosen_b = (
                    [ovr_pool[rng.randrange(len(ovr_pool))] for _ in range(n_ovr)]
                    + [keep_pool[rng.randrange(len(keep_pool))] for _ in range(n_keep)]
                )
            else:
                chosen_b = [branch_pool[rng.randrange(len(branch_pool))] for _ in range(nb)]
            feats_b = [x[0] for x in chosen_b]
            batch_b = _collate_menus(feats_b, device)
            if pure_unfrozen:
                # 梯度截断分叉前向：仅 q_pair (loss_b_pair) 向 pure_core 反传梯度，其余辅助头严格阻断
                out_b = model.forward_branch_split(
                    batch_b["pure_rows"],
                    batch_b["pure_mask"],
                    batch_b["joint_to_pure"],
                    batch_b["cond_state"],
                    batch_b["cond_actions"],
                    batch_b["action_mask"],
                )
            else:
                out_b = model(
                    batch_b["pure_rows"],
                    batch_b["pure_mask"],
                    batch_b["joint_to_pure"],
                    batch_b["cond_state"],
                    batch_b["cond_actions"],
                    batch_b["action_mask"],
                    detach_pure_all=True,
                    detach_root_for_state_heads=True,
                )
            max_a = batch_b["action_mask"].shape[1]
            r_tgt = np.zeros((len(chosen_b), max_a), dtype=np.float32)
            p_tgt = np.zeros((len(chosen_b), max_a, 3), dtype=np.float32)
            adv_ref = np.zeros((len(chosen_b), max_a), dtype=np.float32)
            sample_w = np.ones(len(chosen_b), dtype=np.float32)
            expert_idx_arr = np.zeros(len(chosen_b), dtype=np.int64)
            expert_z_arr = np.zeros(len(chosen_b), dtype=np.float32)
            is_ovr_arr = np.zeros(len(chosen_b), dtype=np.bool_)
            greedy_idx_arr = np.zeros(len(chosen_b), dtype=np.int64)
            for i, item in enumerate(chosen_b):
                rm, pm = item[1], item[2]
                na = len(rm)
                r_tgt[i, :na] = rm
                p_tgt[i, :na] = pm
                if len(item) >= 4 and item[3] is not None:
                    adv_ref[i, :na] = item[3]
                if len(item) >= 5 and item[4] is not None:
                    sample_w[i] = float(item[4])
                if len(item) >= 7 and item[5] is not None and item[6] is not None:
                    expert_idx_arr[i] = min(max(0, int(item[5])), max(0, na - 1))
                    expert_z_arr[i] = float(item[6])
                if len(item) >= 9 and item[7] is not None and item[8] is not None:
                    is_ovr_arr[i] = bool(item[7])
                    greedy_idx_arr[i] = min(max(0, int(item[8])), max(0, na - 1))

            r_tgt_t = torch.from_numpy(r_tgt).to(device)
            p_tgt_t = torch.from_numpy(p_tgt).to(device)
            adv_ref_t = torch.from_numpy(adv_ref).to(device)
            sample_w_t = torch.from_numpy(sample_w).to(device)
            expert_idx_t = torch.from_numpy(expert_idx_arr).to(device)
            expert_z_t = torch.from_numpy(expert_z_arr).to(device)
            is_ovr_t = torch.from_numpy(is_ovr_arr).to(device)
            greedy_idx_t = torch.from_numpy(greedy_idx_arr).to(device)
            mask = batch_b["action_mask"]
            mask_f = mask.float()
            mask_sum = mask_f.sum().clamp_min(1.0)

            # 绝对状态基线 V(s) 拟合菜单合法动作回报均值（三辅助头已与策略主干梯度隔离）
            r_mean_menu = (r_tgt_t * mask_f).sum(dim=-1) / mask_f.sum(dim=-1).clamp_min(1.0)
            loss_b_val = F.smooth_l1_loss(out_b["v_state"] / 20.0, r_mean_menu / 20.0, beta=0.25)

            q_pred = out_b["q_pair"]
            adv_delta = out_b["adv_delta"]
            pair_mask = (mask.unsqueeze(2) & mask.unsqueeze(1)).float()
            eye = torch.eye(max_a, device=device, dtype=torch.bool).unsqueeze(0)
            pair_mask = pair_mask * (~eye).float()
            pair_w = pair_mask * sample_w_t[:, None, None]
            pair_w_sum = pair_w.sum().clamp_min(1.0)

            # 动作级毕业概率校准 BCE + 直接 P(grad) 菜单内精确配对排序差损失（均经 detached action_prob_logits，不干扰主干）
            act_bce = F.binary_cross_entropy_with_logits(
                out_b["action_prob_logits"], p_tgt_t, reduction="none"
            ).mean(dim=-1)
            loss_p_act = (act_bce * mask_f).sum() / mask_sum

            p_grad_pred = torch.sigmoid(out_b["action_prob_logits"][:, :, 0])
            p_grad_tgt = p_tgt_t[:, :, 0]
            pg_diff = p_grad_pred.unsqueeze(2) - p_grad_pred.unsqueeze(1)
            tg_diff = p_grad_tgt.unsqueeze(2) - p_grad_tgt.unsqueeze(1)
            pg_pair_err = F.smooth_l1_loss(pg_diff, tg_diff, reduction="none", beta=0.10)
            loss_p_grad_pair = (pg_pair_err * pair_w).sum() / pair_w_sum

            if pure_exit_distill:
                # Pure Z-Gated ExIt 策略蒸馏：彻底消灭弱信号 r_tgt 噪声回归！
                # GPU 实时 ref_model 算出当前最优 best.pt 的锚定优势 ref_adv_t
                if ref_model is not None:
                    with torch.no_grad():
                        ref_out = ref_model(
                            batch_b["pure_rows"],
                            batch_b["pure_mask"],
                            batch_b["joint_to_pure"],
                            batch_b["cond_state"],
                            batch_b["cond_actions"],
                            batch_b["action_mask"],
                            detach_pure_all=True,
                            detach_root_for_state_heads=True,
                        )
                        ref_adv_t = ref_out["adv_delta"].detach()
                else:
                    ref_adv_t = adv_ref_t

                # A. 非覆写菜单：纯硬锚定 adv_delta == ref_adv，零噪声腐蚀！
                keep_mask_a = (~is_ovr_t).unsqueeze(1) & mask
                if keep_mask_a.any():
                    keep_f = keep_mask_a.float()
                    loss_anchor_keep = ((adv_delta - ref_adv_t).pow(2) * keep_f).sum() / keep_f.sum().clamp_min(1.0)
                else:
                    loss_anchor_keep = torch.zeros((), device=device)

                # B. 真实覆写菜单：仅对 (expert_idx, greedy_idx) 施加有界配对翻转边距损失（分母按整批 B 归一化防尖峰）
                ovr_valid = is_ovr_t & (mask_f.sum(dim=-1) > 1.5) & (expert_idx_t != greedy_idx_t)
                if ovr_valid.any():
                    q_exp = q_pred[ovr_valid].gather(1, expert_idx_t[ovr_valid].unsqueeze(1)).squeeze(1)
                    q_grd = q_pred[ovr_valid].gather(1, greedy_idx_t[ovr_valid].unsqueeze(1)).squeeze(1)
                    z_ovr = expert_z_t[ovr_valid]
                    target_margin = torch.clamp(1.8 + 1.2 * (z_ovr - 1.5), 1.8, 5.0)
                    z_w = torch.clamp(z_ovr / 1.5, 1.0, 2.5)
                    margin_per = F.softplus(target_margin - (q_exp - q_grd)) * z_w
                    loss_exit_margin = margin_per.sum() / float(max(1, len(chosen_b)))

                    a_arange = torch.arange(max_a, device=device).unsqueeze(0)
                    is_pair_act = (a_arange == expert_idx_t.unsqueeze(1)) | (a_arange == greedy_idx_t.unsqueeze(1))
                    other_mask_a = ovr_valid.unsqueeze(1) & mask & (~is_pair_act)
                    if other_mask_a.any():
                        other_f = other_mask_a.float()
                        loss_anchor_other = ((adv_delta - ref_adv_t).pow(2) * other_f).sum() / other_f.sum().clamp_min(1.0)
                    else:
                        loss_anchor_other = torch.zeros((), device=device)
                else:
                    loss_exit_margin = torch.zeros((), device=device)
                    loss_anchor_other = torch.zeros((), device=device)

                loss_policy = (
                    3.0 * loss_anchor_keep
                    + float(exit_margin_weight) * loss_exit_margin
                    + 0.5 * loss_anchor_other
                )
                total_loss = (
                    total_loss
                    + loss_policy
                    + 1.0 * loss_b_val
                    + 0.8 * loss_p_act
                    + 1.5 * loss_p_grad_pair
                )
                logs["loss_branch_val"] += float(loss_b_val.item())
                logs["loss_p_grad_pair"] += float(loss_p_grad_pair.item())
                logs["loss_exit_margin"] += float(loss_exit_margin.item())
                logs["loss_anchor_keep"] += float(loss_anchor_keep.item())
                logs["loss_anchor_other"] += float(loss_anchor_other.item())
                logs["loss_policy_total"] += float(loss_policy.item())
                logs["loss_prob"] += float(loss_p_act.item())
            else:
                # 兼容旧模式：全菜单配对优势差回归 + 滑动近端信赖域 + 合法掩码平滑 ExIt CE
                q_diff = q_pred.unsqueeze(2) - q_pred.unsqueeze(1)        # [B, A, A]
                t_diff = torch.clamp(r_tgt_t.unsqueeze(2) - r_tgt_t.unsqueeze(1), -24.0, 24.0)
                pair_err = F.smooth_l1_loss(q_diff / 15.0, t_diff / 15.0, reduction="none", beta=0.3)
                loss_b_pair = (pair_err * pair_w).sum() / pair_w_sum

                loss_prox = ((adv_delta - adv_ref_t).pow(2) * mask_f).sum() / mask_sum
                has_pure_b = (batch_b["joint_to_pure"] >= 0) & mask
                non_pure_b = (~has_pure_b) & mask
                has_pure_f = has_pure_b.float()
                non_pure_f = non_pure_b.float()
                loss_adv_pure = (adv_delta.pow(2) * has_pure_f).sum() / has_pure_f.sum().clamp_min(1.0)
                loss_adv_note = (adv_delta.pow(2) * non_pure_f).sum() / non_pure_f.sum().clamp_min(1.0)
                loss_adv_reg = float(prox_reg) * loss_prox + float(reg_pure) * loss_adv_pure + float(reg_note) * loss_adv_note

                exit_mask = (expert_z_t >= 1.5) & (mask_f.sum(dim=-1) > 1.5)
                if exit_mask.any():
                    m_sub = mask[exit_mask]
                    mf_sub = mask_f[exit_mask]
                    q_masked = q_pred[exit_mask].masked_fill(~m_sub, -1e9)
                    log_p = F.log_softmax(q_masked / 3.0, dim=-1)
                    nll = -log_p.gather(1, expert_idx_t[exit_mask].unsqueeze(1)).squeeze(1)
                    mean_valid_neg_log_p = -(
                        log_p.masked_fill(~m_sub, 0.0).sum(dim=-1) / mf_sub.sum(dim=-1).clamp_min(1.0)
                    )
                    ce_per = 0.95 * nll + 0.05 * mean_valid_neg_log_p
                    z_w = torch.clamp(expert_z_t[exit_mask] / 1.5, 1.0, 2.5)
                    loss_exit = (ce_per * z_w).sum() / float(max(1, len(chosen_b)))
                else:
                    loss_exit = torch.zeros((), device=device)

                loss_policy = 2.5 * loss_b_pair + 0.25 * loss_exit + loss_adv_reg
                total_loss = (
                    total_loss
                    + 1.0 * loss_b_val
                    + loss_policy
                    + 0.8 * loss_p_act
                    + 1.5 * loss_p_grad_pair
                )
                logs["loss_branch_val"] += float(loss_b_val.item())
                logs["loss_branch_pair"] += float(loss_b_pair.item())
                logs["loss_p_grad_pair"] += float(loss_p_grad_pair.item())
                logs["loss_exit"] += float(loss_exit.item())
                logs["loss_policy_total"] += float(loss_policy.item())
                logs["loss_prox"] += float(loss_prox.item())
                logs["loss_adv_reg"] += float(loss_adv_reg.item())
                logs["loss_prob"] += float(loss_p_act.item())

        # 2. 完整自博弈轨迹批更新：严禁回归 q_taken，且强制 detach_pure_all=True 与 detach_root_for_state_heads=True（防 MC 扭曲 root_blocks -> action_in！）
        if mc_pool:
            nm = min(batch_size, len(mc_pool))
            chosen_m = [mc_pool[rng.randrange(len(mc_pool))] for _ in range(max(1, nm))]
            feats_m = [x[0] for x in chosen_m]
            batch_m = _collate_menus(feats_m, device)
            out_m = model(
                batch_m["pure_rows"],
                batch_m["pure_mask"],
                batch_m["joint_to_pure"],
                batch_m["cond_state"],
                batch_m["cond_actions"],
                batch_m["action_mask"],
                detach_pure_all=True,
                detach_root_for_state_heads=True,
            )
            r_mc = torch.tensor([x[2] for x in chosen_m], dtype=torch.float32, device=device)
            y_mc = torch.from_numpy(np.stack([x[3] for x in chosen_m], axis=0)).to(device)

            loss_mc_v = F.smooth_l1_loss(out_m["v_state"] / 20.0, r_mc / 20.0, beta=0.35)
            loss_mc_p = F.binary_cross_entropy_with_logits(out_m["state_prob_logits"], y_mc)
            total_loss = total_loss + 0.50 * loss_mc_v + 0.80 * loss_mc_p
            logs["loss_mc"] += float((loss_mc_v + loss_mc_p).item())

        total_loss.backward()
        # 独立裁剪 joint_head 与 pure_core，彻底消除 joint_head (~38) 梯度范数将 pure_core (~1) 压小 40 倍的耦合问题
        if head_params:
            torch.nn.utils.clip_grad_norm_(head_params, 1.0)
        if pure_params:
            torch.nn.utils.clip_grad_norm_(pure_params, 1.0)
        optimizer.step()

        # 解耦 L2-SP 锚定：仅在 pure_core 解冻且执行分叉步后，按 eff_pure_lr * pure_anchor_reg 向初始 Cadenza-II 权重温和回拉
        if did_branch_step and pure_unfrozen and pure_ref is not None:
            if float(pure_anchor_reg) > 0.0 and anchor_lr > 0.0:
                l2sp_coeff = min(0.5, anchor_lr * float(pure_anchor_reg))
                with torch.no_grad():
                    for name, p in model.pure_core.named_parameters():
                        if not p.requires_grad:
                            continue
                        ref = pure_ref.get(name)
                        if ref is None:
                            continue
                        if ref.device != p.device or ref.dtype != p.dtype:
                            ref = ref.to(device=p.device, dtype=p.dtype)
                        p.sub_(l2sp_coeff * (p - ref))
            with torch.no_grad():
                logs["loss_pure_anchor"] += float(model.pure_anchor_loss(pure_ref).item())

        logs["loss_total"] += float(total_loss.item())

    b_denom = max(1, branch_steps)
    for k in (
        "loss_branch_val",
        "loss_branch_pair",
        "loss_p_grad_pair",
        "loss_exit",
        "loss_exit_margin",
        "loss_anchor_keep",
        "loss_anchor_other",
        "loss_policy_total",
        "loss_prox",
        "loss_adv_reg",
        "loss_prob",
        "loss_pure_anchor",
    ):
        logs[k] /= b_denom
    for k in ("loss_total", "loss_mc"):
        logs[k] /= max(1, effective_steps)
    return logs


def _calibrate_state_prob_head(
    model: ConditionedJointGradNet,
    mc_pool: list,
    device: torch.device,
    *,
    steps: int = 300,
    batch_size: int = 256,
    lr: float = 1e-3,
    min_lr: float = 1e-4,
    rng: Random,
) -> dict[str, float]:
    """终局无损早退概率头校准：冻结除 state_prob_head 外全部参数，对 Q 策略 100.000% 零改动。"""
    if not mc_pool:
        return {"cal_samples": 0, "cal_bce_loss": 0.0}

    # 冻结所有非 state_prob_head 参数；提取冻结的 root_norm 输出 r 缓存后对 state_prob_head 做纯 BCE 余弦退火微调
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.state_prob_head.parameters():
        p.requires_grad_(True)
    model.eval()

    # 抽最多 32768 条 best_path on-policy 轨迹缓存 r 特征（兼顾大样本统计精度与秒级完成）
    n_pool = len(mc_pool)
    max_cache = min(n_pool, 32768)
    if n_pool <= max_cache:
        chosen = mc_pool
    else:
        chosen = [mc_pool[idx] for idx in rng.sample(range(n_pool), max_cache)]

    captured_r: list[torch.Tensor] = []

    def _hook(_mod, _inp, out):
        captured_r.append(out.detach().float())

    handle = model.root_norm.register_forward_hook(_hook)
    r_chunks: list[torch.Tensor] = []
    y_chunks: list[np.ndarray] = []
    extract_bs = max(32, min(batch_size, 256))
    try:
        with torch.inference_mode():
            for st in range(0, len(chosen), extract_bs):
                ed = min(len(chosen), st + extract_bs)
                sub = chosen[st:ed]
                captured_r.clear()
                batch_m = _collate_menus([x[0] for x in sub], device)
                _ = model(
                    batch_m["pure_rows"],
                    batch_m["pure_mask"],
                    batch_m["joint_to_pure"],
                    batch_m["cond_state"],
                    batch_m["cond_actions"],
                    batch_m["action_mask"],
                )
                r_chunks.append(captured_r[0])
                y_chunks.append(np.stack([x[3] for x in sub], axis=0))
    finally:
        handle.remove()

    r_all = torch.cat(r_chunks, dim=0)  # [N, width]
    y_all = torch.from_numpy(np.concatenate(y_chunks, axis=0)).to(device=device, dtype=torch.float32)
    n_cal = r_all.shape[0]

    model.state_prob_head.train()
    opt = torch.optim.AdamW(model.state_prob_head.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=min_lr)
    bce_sum = 0.0
    cal_bs = min(batch_size, n_cal)
    for _ in range(steps):
        idx = torch.randint(0, n_cal, (cal_bs,), device=device)
        opt.zero_grad(set_to_none=True)
        logits = model.state_prob_head(r_all[idx])
        loss = F.binary_cross_entropy_with_logits(logits, y_all[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.state_prob_head.parameters(), 1.0)
        opt.step()
        scheduler.step()
        bce_sum += float(loss.item())

    model.eval()
    return {"cal_samples": n_cal, "cal_bce_loss": bce_sum / max(1, steps)}


def _stage_avg_brier(val_dict: dict[str, Any] | None, stage: str) -> float | None:
    if not isinstance(val_dict, dict):
        return None
    if stage in ("universal", "balanced_refine"):
        keys = ("light_dust_pot5_note15", "light_dust_pot0_note0", "meta32_pot5_note15", "meta32_pot0_note0")
    else:
        keys = ("light_dust_pot5_note15", "light_dust_pot0_note0", "light_dust_yemao_pot5_note15")
    vals = [
        float(val_dict[k]["mid_grad_brier"])
        for k in keys
        if isinstance(val_dict.get(k), dict) and "mid_grad_brier" in val_dict[k]
    ]
    return float(np.mean(vals)) if vals else None


def _load_state_dict_compat(
    model: ConditionedJointGradNet,
    sd: dict[str, torch.Tensor],
) -> list[str]:
    """向后兼容加载旧代 (148/68 或 160/76) state_dict：仅对 root_in.0.weight / action_in.0.weight 尾部新增特征列零填充。"""
    patched = dict(sd)
    cur_sd = model.state_dict()
    expanded: list[str] = []
    for key in ("root_in.0.weight", "action_in.0.weight"):
        if key not in patched or key not in cur_sd:
            continue
        src_w = patched[key]
        dst_w = cur_sd[key]
        if (
            src_w.ndim == 2
            and dst_w.ndim == 2
            and src_w.shape[0] == dst_w.shape[0]
            and src_w.shape[1] < dst_w.shape[1]
        ):
            padded = torch.zeros(dst_w.shape, dtype=src_w.dtype, device=src_w.device)
            padded[:, : src_w.shape[1]] = src_w
            patched[key] = padded
            expanded.append(f"{key}:{src_w.shape[1]}->{dst_w.shape[1]}")
    model.load_state_dict(patched, strict=True)
    return expanded


def save_ckpt(path: Path, model: ConditionedJointGradNet, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "architecture": model.architecture,
            "model_kwargs": {
                "width": model.width,
                "state_blocks": model.state_blocks_count,
                "action_blocks": model.action_blocks_count,
            },
            "cond_state_dim": COND_STATE_DIM,
            "cond_action_dim": COND_ACTION_DIM,
            "state_dict": model.state_dict(),
            "meta": meta,
        },
        tmp,
    )
    os.replace(tmp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stella Tower Lab 条件化联合模型训练器")
    parser.add_argument(
        "--stage",
        choices=("universal", "specialize_light_dust", "specialize_light_dust_guide", "balanced_refine"),
        default="universal",
    )
    parser.add_argument("--init-checkpoint", type=Path, default=None, help="可选热启动权重（阶段 2 或 v2 续训）")
    parser.add_argument("--run-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "runs" / "universal_v2")
    parser.add_argument("--drive-backup-dir", type=Path, default=None, help="可选 Google Drive 断点备份目录")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--episodes", type=int, default=None, help="每轮自博弈对局总数（默认 1024）")
    parser.add_argument("--branches", type=int, default=None, help="每轮 CRN 精标分叉菜单总数（默认 320，--rsi-mode 默认 384，--pure-exit-distill 默认 512）")
    parser.add_argument("--branch-rollouts", type=int, default=None, help="每个分叉动作 CRN 续局数（默认 16，--rsi-mode 默认 32，--pure-exit-distill Stage 1 默认 16）")
    parser.add_argument("--confirm-rollouts", type=int, default=48, help="--pure-exit-distill 下 Stage 2 候选覆写菜单补跑后的总 CRN 续局数（默认 48）")
    parser.add_argument("--pure-exit-distill", action="store_true", help="启用 Pure Z-Gated ExIt 策略蒸馏（两阶段 CRN + GPU 实时 ref_model 硬锚 + 有界翻转边距）")
    parser.add_argument("--sim-batch", type=int, default=64)
    parser.add_argument("--updates-per-round", type=int, default=180)
    parser.add_argument("--train-batch", type=int, default=128)
    parser.add_argument("--unfreeze-round", type=int, default=7, help="第几轮起低学习率解冻 Cadenza-II 主干")
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--val-games", type=int, default=64)
    parser.add_argument("--val-seed-base", type=int, default=2026990000, help="独立验证种子基址（严禁等于盲测 2026880000）")
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--pure-lr", type=float, default=4.0e-6, help="解冻 pure_core 学习率（建议 3e-6~5e-6）")
    parser.add_argument("--prox-reg", type=float, default=0.035, help="滑动近端信赖域系数（锚定在当前 best.pt 的 adv_ref）")
    parser.add_argument("--reg-pure", type=float, default=0.004, help="有纯潜能先验动作的 adv_delta L2 正则系数")
    parser.add_argument("--reg-note", type=float, default=0.0008, help="无纯潜能先验动作(如 BUY_NOTE)的 adv_delta L2 正则系数")
    parser.add_argument("--pure-anchor-reg", type=float, default=10.0, help="解冻 pure_core 解耦 L2-SP 锚定系数（步长=eff_pure_lr*reg，默认 4e-6*10=4e-5/步）")
    parser.add_argument(
        "--use-smooth-train-obj",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="训练期启用平滑塑形目标（评估与终评仍严格保持原始 DEFAULT_UNIVERSAL_OBJECTIVE / guide.objective）",
    )
    parser.add_argument(
        "--train-concerto-extra-w",
        type=float,
        default=None,
        help="训练期协奏 2~5 级额外权重（默认 0.35，--rsi-mode 默认 0.20）",
    )
    parser.add_argument(
        "--rsi-mode",
        action="store_true",
        help="启用全套 RSI 递归自改进模式（毕业率优先塑形 + 32 续局 + 384 分叉 + 1024 对局 + 后悔点挖掘）",
    )
    parser.add_argument(
        "--use-fast-cpp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="若已编译 C++17 stella_fast 则启用 FastJointEpisode + C++17 特征核（不可用时自动无缝回退纯 Python）",
    )
    parser.add_argument(
        "--enable-regret-mining",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="启用惜败局与高后悔转折点自动挖掘加权",
    )
    parser.add_argument(
        "--promote-metric",
        choices=("composite", "grad_first"),
        default="composite",
        help="验证晋级门控口径（composite=原分层总分，grad_first=毕业率优先加权）",
    )
    parser.add_argument(
        "--ceiling-probe-games",
        type=int,
        default=0,
        help="训练结束后在非盲测验证种子上跑在线 CRN 搜索上限探测的对局数（0=跳过）",
    )
    parser.add_argument(
        "--ceiling-probe-rollouts",
        type=int,
        default=32,
        help="上限探测器每动作在线 CRN 续局数（推荐 32~48）",
    )
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--seed", type=int, default=2026200001)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    # 解析 RSI / v2 默认值（显式命令行参数始终优先）
    if args.episodes is None:
        args.episodes = 1024
    if args.branches is None:
        args.branches = 512 if args.pure_exit_distill else (384 if args.rsi_mode else 320)
    if args.branch_rollouts is None:
        args.branch_rollouts = 16 if args.pure_exit_distill else (32 if args.rsi_mode else 16)
    if args.train_concerto_extra_w is None:
        args.train_concerto_extra_w = 0.20 if args.rsi_mode else 0.35
    if args.rsi_mode:
        args.enable_regret_mining = True

    validate_val_seed_base(args.val_seed_base)

    # 初始化并自检可选 C++17 快速后端
    _resolve_episode_factory(bool(args.use_fast_cpp))
    if args.use_fast_cpp:
        ensure_trainer_on_path()
        from stella.joint_current.world import JointWorld

        cpp_info = _verify_fast_cpp_backend(JointWorld().config.rules)
        if cpp_info.get("active"):
            print(
                f"[fast_cpp] ACTIVE verified {cpp_info['steps_checked']} steps "
                f"(max_err pure={cpp_info['max_pure_err']:.2e} state={cpp_info['max_state_err']:.2e} "
                f"act={cpp_info['max_act_err']:.2e}, encode_speedup={cpp_info['speedup_encode']:.2f}x)",
                flush=True,
            )
        else:
            print(f"[fast_cpp] unavailable ({cpp_info.get('reason')}), using pure Python fallback", flush=True)

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    args.run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.run_dir / "metrics.jsonl"
    best_path = args.run_dir / "best.pt"
    latest_path = args.run_dir / "latest.pt"
    actor_path = args.run_dir / "actor_sync.pt"

    model_kwargs = {"width": args.width, "state_blocks": 3, "action_blocks": 2}
    model = ConditionedJointGradNet.from_cadenza_ii(
        CADENZA_II_PT,
        device=device,
        freeze_pure=True,
        **model_kwargs,
    )
    # 始终保留初始 Cadenza-II pure_core 权重快照作为锚定基准，防解冻后遗忘原版排序
    pure_ref = model.snapshot_pure_params()

    start_round = 1
    best_score = -1e18
    if args.resume and latest_path.is_file():
        saved = torch.load(latest_path, map_location="cpu", weights_only=True)
        expanded = _load_state_dict_compat(model, saved["state_dict"])
        meta = saved.get("meta", {})
        start_round = int(meta.get("round", 0)) + 1
        best_score = float(meta.get("best_score", -1e18))
        exp_msg = f" expanded={expanded}" if expanded else ""
        print(f"[resume] Loaded {latest_path} -> round {start_round}, best_score={best_score:.3f}{exp_msg}", flush=True)
    elif args.init_checkpoint is not None and args.init_checkpoint.is_file():
        saved = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        expanded = _load_state_dict_compat(model, saved["state_dict"])
        exp_msg = f" expanded={expanded}" if expanded else ""
        print(f"[init] Warm-started from {args.init_checkpoint}{exp_msg}", flush=True)

    print(f"[init] stage={args.stage} device={device} params={model.trainable_parameter_summary()}", flush=True)

    # 第 0 轮基线评测（验证零退化起点）
    if start_round == 1:
        t_ev = time.perf_counter()
        val0 = evaluate_model_on_val(
            model,
            device,
            stage=args.stage,
            val_games=args.val_games,
            seed_base=args.val_seed_base,
            use_fast_cpp=args.use_fast_cpp,
            promote_metric=args.promote_metric,
        )
        best_score = val0["promotion_score"]
        save_ckpt(best_path, model, {"round": 0, "stage": args.stage, "best_score": best_score, "promote_metric": args.promote_metric, "val": val0})
        save_ckpt(actor_path, model, {"round": 0, "stage": args.stage})
        row0 = {"round": 0, "stage": args.stage, "val_seconds": round(time.perf_counter() - t_ev, 2), "val": val0}
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row0, ensure_ascii=False) + "\n")
        print(
            f"[round 00 BASELINE] {args.promote_metric}={best_score:.3f} (comp={val0['composite_score']:.3f}) | "
            f"LD(5/15) grad={val0['light_dust_pot5_note15']['graduated_rate']*100:.1f}% "
            f"m6={val0['light_dust_pot5_note15']['all_must6_rate']*100:.1f}% "
            f"c1={val0['light_dust_pot5_note15']['all_concerto_lv1_rate']*100:.1f}% "
            f"R={val0['light_dust_pot5_note15']['avg_tiered_reward']:.2f}",
            flush=True,
        )
    else:
        if best_path.is_file():
            shutil.copy2(best_path, actor_path)
        else:
            save_ckpt(actor_path, model, {"round": start_round - 1, "stage": args.stage})

    def _is_no_decay(name: str, param: nn.Parameter) -> bool:
        lname = name.lower()
        return (
            param.ndim <= 1
            or lname.endswith(".bias")
            or "norm" in lname
            or "prior_scale" in lname
            or lname.startswith("tail_action.")
        )

    def make_optimizer(unfrozen: bool, lr_val: float) -> torch.optim.Optimizer:
        if unfrozen:
            # 解冻 pure_core 时保持 tail_action 冻结，且 pure_core 全参数 weight_decay=0.0（由解耦 L2-SP 向 pure_ref 锚定，绝不向 0 衰减）
            model.set_pure_trainable(True, include_tail=False)
            pure_ids = {id(p) for p in model.pure_core.parameters()}
            head_decay, head_no_decay = [], []
            pure_all = []
            for name, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                if id(p) in pure_ids:
                    pure_all.append(p)
                elif _is_no_decay(name, p):
                    head_no_decay.append(p)
                else:
                    head_decay.append(p)
            eff_pure_lr = args.pure_lr * (lr_val / max(1e-12, float(args.lr)))
            groups = []
            if head_decay:
                groups.append({"params": head_decay, "lr": lr_val * 0.4, "weight_decay": 1e-4})
            if head_no_decay:
                groups.append({"params": head_no_decay, "lr": lr_val * 0.4, "weight_decay": 0.0})
            if pure_all:
                groups.append({"params": pure_all, "lr": eff_pure_lr, "weight_decay": 0.0})
            return torch.optim.AdamW(groups)

        model.set_pure_trainable(False)
        head_decay, head_no_decay = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if _is_no_decay(name, p):
                head_no_decay.append(p)
            else:
                head_decay.append(p)
        groups = []
        if head_decay:
            groups.append({"params": head_decay, "lr": lr_val, "weight_decay": 1e-4})
        if head_no_decay:
            groups.append({"params": head_no_decay, "lr": lr_val, "weight_decay": 0.0})
        return torch.optim.AdamW(groups)

    cur_lr = float(args.lr)
    is_unfrozen = start_round >= args.unfreeze_round
    optimizer = make_optimizer(is_unfrozen, cur_lr)

    # Pure Z-Gated ExIt 模式下常驻 GPU 的实时 ref_model（严格同步当前最优 best.pt，零梯度）
    ref_model: ConditionedJointGradNet | None = None
    if args.pure_exit_distill:
        ref_model = ConditionedJointGradNet.from_cadenza_ii(
            CADENZA_II_PT,
            device=device,
            freeze_pure=True,
            **model_kwargs,
        )
        if best_path.is_file():
            ref_sd = torch.load(best_path, map_location="cpu", weights_only=True)["state_dict"]
            ref_model.load_state_dict(ref_sd, strict=True)
        else:
            ref_model.load_state_dict(model.state_dict(), strict=True)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    mc_buffer: deque = deque(maxlen=80000)
    branch_buffer: deque = deque(maxlen=(2400 if args.pure_exit_distill else 12000))
    rng = Random(args.seed + start_round * 997)

    mp_ctx = mp.get_context("spawn") if args.workers > 1 else None

    for r in range(start_round, args.rounds + 1):
        t_r = time.perf_counter()
        if not is_unfrozen and r >= args.unfreeze_round:
            is_unfrozen = True
            optimizer = make_optimizer(True, cur_lr)
            print(f"[round {r:02d}] Unfroze Cadenza-II pure_core (tail_action frozen, lr={cur_lr:.2e}, pure_lr={args.pure_lr})", flush=True)

        # 收紧探索退火：eps 0.08 -> 0.02, temp 0.30 -> 0.10（避免大温度打乱 Cadenza-II 精细潜能分布）
        frac = (r - 1) / max(1, args.rounds - 1)
        eps_r = max(0.02, 0.08 - 0.06 * frac)
        temp_r = max(0.10, 0.30 - 0.20 * frac)

        # 1. 多进程并行收集自博弈轨迹 + 分桶配额 CRN 精标分叉菜单
        n_w = max(1, args.workers)
        ep_per_w = [args.episodes // n_w + (1 if i < args.episodes % n_w else 0) for i in range(n_w)]
        br_per_w = [args.branches // n_w + (1 if i < args.branches % n_w else 0) for i in range(n_w)]
        worker_args = [
            (
                i,
                args.stage,
                str(actor_path),
                model_kwargs,
                ep_per_w[i],
                br_per_w[i],
                args.branch_rollouts,
                args.sim_batch,
                eps_r,
                temp_r,
                args.seed + r * 10007 + i * 131,
                str(device),
                bool(args.use_smooth_train_obj),
                float(args.train_concerto_extra_w),
                bool(args.rsi_mode),
                bool(args.enable_regret_mining),
                bool(args.use_fast_cpp),
                bool(args.pure_exit_distill),
                int(args.confirm_rollouts),
            )
            for i in range(n_w)
            if ep_per_w[i] > 0
        ]

        t_col = time.perf_counter()
        if len(worker_args) == 1:
            results = [_worker_collect(worker_args[0])]
        else:
            with mp_ctx.Pool(processes=len(worker_args)) as pool:
                results = pool.map(_worker_collect, worker_args)
        col_sec = time.perf_counter() - t_col

        # actor_path 始终锚定在 best_path，本轮采得的均为干净 on-policy 样本 -> 立即提交入池永不丢弃！
        round_mc: list = []
        round_br: list = []
        round_buckets = {name: 0 for name, _ in BRANCH_BUCKET_QUOTAS}
        round_near_miss = 0
        round_high_regret = 0
        round_stage2_confirmed = 0
        round_exit_expert = 0
        round_exit_override = 0
        for res in results:
            round_mc.extend(res["mc_samples"])
            round_br.extend(res["branch_samples"])
            round_near_miss += int(res.get("near_miss_eps", 0))
            round_high_regret += int(res.get("high_regret_branches", 0))
            round_stage2_confirmed += int(res.get("stage2_confirmed_branches", 0))
            round_exit_expert += int(res.get("exit_expert_branches", 0))
            round_exit_override += int(res.get("exit_override_branches", 0))
            for bname, cnt in res.get("branch_bucket_counts", {}).items():
                if bname in round_buckets:
                    round_buckets[bname] += int(cnt)
        new_mc = len(round_mc)
        new_br = len(round_br)
        mc_buffer.extend(round_mc)
        branch_buffer.extend(round_br)

        # 2. GPU 监督梯度更新（历史 + 本轮已入池的干净样本）
        t_opt = time.perf_counter()
        eff_pure_lr_r = args.pure_lr * (cur_lr / max(1e-12, float(args.lr)))
        train_logs = _train_step_updates(
            model,
            optimizer,
            list(mc_buffer),
            list(branch_buffer),
            device,
            steps=args.updates_per_round,
            batch_size=args.train_batch,
            rng=rng,
            prox_reg=args.prox_reg,
            reg_pure=args.reg_pure,
            reg_note=args.reg_note,
            pure_ref=pure_ref,
            pure_anchor_reg=args.pure_anchor_reg,
            eff_pure_lr=eff_pure_lr_r,
            pure_exit_distill=bool(args.pure_exit_distill),
            ref_model=ref_model,
        )
        opt_sec = time.perf_counter() - t_opt

        # 3. 严格验证门控晋级与自适应学习率回滚（严禁未验证覆写 actor_path，且绝不丢弃干净经验池！）
        val_res = None
        promoted = False
        rolled_back = False
        if (r % args.eval_every == 0) or (r == args.rounds):
            val_res = evaluate_model_on_val(
                model,
                device,
                stage=args.stage,
                val_games=args.val_games,
                seed_base=args.val_seed_base,
                use_fast_cpp=args.use_fast_cpp,
                promote_metric=args.promote_metric,
            )
            sc = val_res["promotion_score"]
            if sc > best_score:
                best_score = sc
                promoted = True
                save_ckpt(best_path, model, {"round": r, "stage": args.stage, "best_score": best_score, "promote_metric": args.promote_metric, "val": val_res})
                save_ckpt(actor_path, model, {"round": r, "stage": args.stage})
                if ref_model is not None:
                    ref_model.load_state_dict(model.state_dict(), strict=True)
                    # 晋级进入下一代 RSI：淘汰超过 2 轮的老旧分叉条目，紧跟当前代策略 π_k
                    max_fresh = max(len(round_br), 2 * int(args.branches))
                    while len(branch_buffer) > max_fresh:
                        branch_buffer.popleft()
            elif sc >= best_score - 0.5:
                # 容差内保留当前权重继续微调，但 actor_path 严格保持指向 best_path
                pass
            else:
                # 退化超 0.5 分：保留干净经验池，回滚模型权重到 best + 自适应衰减 lr + 重建优化器清空动量！
                rolled_back = True
                cur_lr = max(5e-6, cur_lr * 0.7)
                if best_path.is_file():
                    best_sd = torch.load(best_path, map_location="cpu", weights_only=True)["state_dict"]
                    model.load_state_dict(best_sd, strict=True)
                optimizer = make_optimizer(is_unfrozen, cur_lr)

        save_ckpt(latest_path, model, {"round": r, "stage": args.stage, "best_score": best_score})

        if args.drive_backup_dir is not None and (promoted or r % max(2, args.eval_every) == 0 or r == args.rounds):
            args.drive_backup_dir.mkdir(parents=True, exist_ok=True)
            for p in (best_path, latest_path, metrics_path):
                if p.is_file():
                    shutil.copy2(p, args.drive_backup_dir / p.name)

        row = {
            "round": r,
            "stage": args.stage,
            "unfrozen": is_unfrozen,
            "lr": cur_lr,
            "eps": round(eps_r, 4),
            "temp": round(temp_r, 4),
            "new_mc": new_mc,
            "new_branches": new_br,
            "branch_buf": len(branch_buffer),
            "branch_buckets": round_buckets,
            "near_miss_eps": round_near_miss,
            "high_regret_branches": round_high_regret,
            "stage2_confirmed_branches": round_stage2_confirmed,
            "exit_expert_branches": round_exit_expert,
            "exit_override_branches": round_exit_override,
            "collect_sec": round(col_sec, 2),
            "opt_sec": round(opt_sec, 2),
            "round_sec": round(time.perf_counter() - t_r, 2),
            "train": {k: round(v, 5) for k, v in train_logs.items()},
            "promoted": promoted,
            "rolled_back": rolled_back,
            "best_score": round(best_score, 4),
            "val": val_res,
        }
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        bucket_alias = {
            "PAGE_LATE_REROLL": "PLRr",
            "PAGE_REGULAR": "PReg",
            "PAGE_CRITICAL": "PCrt",
            "SHOP": "Shop",
            "ENHANCE_PAGE": "Enh",
            "EVENT": "Evt",
        }
        b_str = "/".join(f"{bucket_alias.get(k, k[:4])}={v}" for k, v in round_buckets.items())
        if args.pure_exit_distill:
            msg = (
                f"[round {r:02d}/{args.rounds}] col={col_sec:.1f}s opt={opt_sec:.1f}s "
                f"mc={new_mc} br={new_br}(buf={len(branch_buffer)},s2={round_stage2_confirmed},ovr={round_exit_override},{b_str}) lr={cur_lr:.2e} "
                f"loss={train_logs['loss_total']:.4f} "
                f"(pol={train_logs['loss_policy_total']:.4f}, mgn={train_logs['loss_exit_margin']:.4f}, "
                f"keep={train_logs['loss_anchor_keep']:.4f}, oth={train_logs['loss_anchor_other']:.4f}, "
                f"val={train_logs['loss_branch_val']:.4f}, prob={train_logs['loss_prob']:.4f})"
            )
        else:
            msg = (
                f"[round {r:02d}/{args.rounds}] col={col_sec:.1f}s opt={opt_sec:.1f}s "
                f"mc={new_mc} br={new_br}(buf={len(branch_buffer)},hr={round_high_regret},ex={round_exit_expert}/{round_exit_override},{b_str}) lr={cur_lr:.2e} "
                f"loss={train_logs['loss_total']:.4f} "
                f"(val={train_logs['loss_branch_val']:.4f}, pair={train_logs['loss_branch_pair']:.4f}, "
                f"exit={train_logs['loss_exit']:.4f}, pg={train_logs['loss_p_grad_pair']:.4f}, reg={train_logs['loss_adv_reg']:.4f}, prob={train_logs['loss_prob']:.4f})"
            )
        if val_res is not None:
            ld = val_res["light_dust_pot5_note15"]
            tag = "*BEST*" if promoted else ("[ROLLBACK]" if rolled_back else "")
            msg += (
                f" | VAL {args.promote_metric}={val_res['promotion_score']:.2f}(comp={val_res['composite_score']:.2f}){tag} "
                f"LD(5/15) grad={ld['graduated_rate']*100:.1f}% m6={ld['all_must6_rate']*100:.1f}% "
                f"c1={ld['all_concerto_lv1_rate']*100:.1f}% R={ld['avg_tiered_reward']:.2f} "
                f"brier={ld['mid_grad_brier']:.3f}"
            )
            sw = val_res.get("grad_prob_weight_sweep")
            if sw:
                sw_str = "/".join(f"{k}:{v['graduated_rate']*100:.1f}%" for k, v in sw.items())
                msg += f" sw[{sw_str}]"
            if "meta32_pot5_note15" in val_res:
                m32 = val_res["meta32_pot5_note15"]
                msg += (
                    f" | M32(5/15) grad={m32['graduated_rate']*100:.1f}% "
                    f"c1={m32['all_concerto_lv1_rate']*100:.1f}% R={m32['avg_tiered_reward']:.2f}"
                )
        print(msg, flush=True)

    # 4. 终局无损早退概率头校准（仅微调 state_prob_head，Q 选牌策略 100.000% 零改动！）
    if best_path.is_file() and mc_buffer:
        t_cal = time.perf_counter()
        best_ckpt = torch.load(best_path, map_location="cpu", weights_only=True)
        model.load_state_dict(best_ckpt["state_dict"], strict=True)
        pre_val = best_ckpt.get("meta", {}).get("val")
        pre_brier = _stage_avg_brier(pre_val, args.stage)
        cal_logs = _calibrate_state_prob_head(
            model,
            list(mc_buffer),
            device,
            steps=300,
            batch_size=256,
            lr=1e-3,
            min_lr=1e-4,
            rng=rng,
        )
        cal_val = evaluate_model_on_val(
            model,
            device,
            stage=args.stage,
            val_games=args.val_games,
            seed_base=args.val_seed_base,
            use_fast_cpp=args.use_fast_cpp,
            promote_metric=args.promote_metric,
        )
        cal_sc = float(cal_val["promotion_score"])
        post_brier = _stage_avg_brier(cal_val, args.stage)
        if post_brier is None:
            post_brier = float(cal_val["light_dust_pot5_note15"]["mid_grad_brier"])
        # 确认 Q 策略零退化且按 stage 整体平均 Brier 改善（或无基线时直接接受）才覆写 best.pt
        accepted = (cal_sc >= best_score - 1e-4) and (pre_brier is None or post_brier <= pre_brier + 1e-6)
        if accepted:
            save_ckpt(
                best_path,
                model,
                {
                    "round": args.rounds,
                    "stage": args.stage,
                    "best_score": cal_sc,
                    "promote_metric": args.promote_metric,
                    "calibrated_state_prob_head": True,
                    "val": cal_val,
                },
            )
            if args.drive_backup_dir is not None:
                args.drive_backup_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(best_path, args.drive_backup_dir / best_path.name)
        cal_row = {
            "round": "calibrate_prob_head",
            "stage": args.stage,
            "cal_sec": round(time.perf_counter() - t_cal, 2),
            "cal": cal_logs,
            "accepted": accepted,
            "pre_brier": round(pre_brier, 5) if pre_brier is not None else None,
            "post_brier": round(post_brier, 5),
            "best_score": round(best_score, 4),
            "val": cal_val,
        }
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(cal_row, ensure_ascii=False) + "\n")
        if args.drive_backup_dir is not None and metrics_path.is_file():
            shutil.copy2(metrics_path, args.drive_backup_dir / metrics_path.name)
        print(
            f"[calibrate_prob_head] samples={cal_logs['cal_samples']} bce={cal_logs['cal_bce_loss']:.4f} "
            f"{args.promote_metric}={cal_sc:.3f} (best={best_score:.3f}) avg_brier={pre_brier if pre_brier is not None else -1:.3f}->{post_brier:.3f} "
            f"accepted={accepted} ({time.perf_counter() - t_cal:.1f}s)",
            flush=True,
        )

    # 5. 可选经验 Bayes 理论上限探测（在线 CRN 搜索，严格非盲测种子）
    if args.ceiling_probe_games > 0 and best_path.is_file():
        best_ckpt = torch.load(best_path, map_location="cpu", weights_only=True)
        model.load_state_dict(best_ckpt["state_dict"], strict=True)
        probe_path = args.run_dir / "ceiling_probe.json"
        probe = run_ceiling_probe(
            model,
            device,
            games=args.ceiling_probe_games,
            seed_base=args.val_seed_base,
            rollouts_per_action=args.ceiling_probe_rollouts,
            sim_batch=args.sim_batch,
            use_fast_cpp=args.use_fast_cpp,
            out_path=probe_path,
        )
        print(
            f"[ceiling_probe] games={probe['games']} rollouts={probe['rollouts_per_action']} "
            f"greedy_grad={probe['greedy_baseline']['graduated_rate']*100:.1f}% -> "
            f"search_grad={probe['online_crn_search']['graduated_rate']*100:.1f}% "
            f"(delta={probe['delta_grad']*100:+.1f}pp, R={probe['greedy_baseline']['avg_tiered_reward']:.2f}->"
            f"{probe['online_crn_search']['avg_tiered_reward']:.2f}, {probe['elapsed_sec']:.1f}s)",
            flush=True,
        )
        if args.drive_backup_dir is not None and probe_path.is_file():
            args.drive_backup_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(probe_path, args.drive_backup_dir / probe_path.name)


if __name__ == "__main__":
    main()
