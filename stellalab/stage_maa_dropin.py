"""零 PyTorch 自包含 MaaStellaSora `joint_engine/` v4 打包、静态卫生审计与独立冒烟验证工具。

核心契约与安全防线：
1. **默认仅落盘暂存目录（Staging-Only Dry Run）**：
   - 默认输出至 `<repo>/.tmp/maa_staging/joint_engine/`（可由 `--staging-dir` 指定）；
   - **绝不触碰**外部 `MaaStellaSora` 安装目录，仅当用户显式传入 `--apply-to-live` 与 `--live-plugin-root`（或设置 `MAA_STELLA_SORA_ROOT`）且全部静态审计与独立冒烟均通过后，
     才先备份旧目录再原子同步至目标实机目录；
2. **零外部依赖重写（Self-Contained Hygiene）**：
   - 将 `stellalab/` 权威源码干净重写为自包含包：
     `joint_engine/{__init__.py, modifiers.py, objectives.py, event_parity.py, f20_exact.py,
     features.py, policy.py, tiny_rollout.py, native_sim.py, online_search.py, advisor.py,
     stella_sim_native.dll, config.json}`；
   - 仅依赖 Python 标准库、`numpy`、以及 MaaStellaSora 自带的 `..critic.*` / `..deployment_preset` / `../data/note_rules.json`；
3. **双层强制校验**：
   - **静态 + AST 卫生审计**：严禁出现 `import torch` / `from torch` / 开发者本地盘符路径 / `stellalab` /
     `integrated_r3` / `ensure_trainer_on_path` / `TRAINER_ROOT` / `MAA_NEURAL_ROOT`，并全量编译校验语法；
   - **嵌入式独立 Python 冒烟**：剥离项目根路径，以隔离方式导入暂存
     `joint_engine` 并端到端实测 v4 `172/88` 双阶段头推理、`0.55M` Tiny-Net 推理、在线搜索（含 2-Ply 与 F20 精确求解）、
     以及缺失 DLL 时的无异常 fail-open 回退。
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from typing import Any, Mapping, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stellalab import MAA_NEURAL_ROOT, maa_data_file

DEFAULT_STAGING_DIR = PROJECT_ROOT / ".tmp" / "maa_staging" / "joint_engine"
_ENV_MAA_ROOT = os.environ.get("MAA_STELLA_SORA_ROOT", "").strip()
DEFAULT_LIVE_PLUGIN_ROOT: Path | None = (
    Path(_ENV_MAA_ROOT) / "agent" / "custom" / "climb_tower_neural"
    if _ENV_MAA_ROOT
    else None
)
UPSTREAM_MAA_PLUGIN_ROOT = MAA_NEURAL_ROOT

REQUIRED_STAGED_FILES: tuple[str, ...] = (
    "__init__.py",
    "modifiers.py",
    "objectives.py",
    "event_parity.py",
    "f20_exact.py",
    "features.py",
    "policy.py",
    "tiny_rollout.py",
    "native_sim.py",
    "online_search.py",
    "advisor.py",
    "config.json",
)

FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "import torch",
    "from torch",
    "stellalab",
    "integrated_r3",
    "ensure_trainer_on_path",
    "TRAINER_ROOT",
    "MAA_NEURAL_ROOT",
)
FORBIDDEN_LOCAL_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[/\\](?:AI|Users|MaaStellaSora))",
    re.IGNORECASE,
)

FORBIDDEN_IMPORT_ROOTS: frozenset[str] = frozenset(
    ("torch", "stellalab", "integrated_r3", "stella")
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_utf8(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.replace("\r\n", "\n"), encoding="utf-8", newline="\n")


def _extract_source_slice(src_text: str, start_marker: str, end_marker: str | None = None) -> str:
    idx0 = src_text.find(start_marker)
    if idx0 < 0:
        raise RuntimeError(f"Start marker not found: {start_marker!r}")
    if end_marker is None:
        return src_text[idx0:]
    idx1 = src_text.find(end_marker, idx0)
    if idx1 < 0:
        raise RuntimeError(f"End marker not found: {end_marker!r}")
    return src_text[idx0:idx1]


# ============================================================================
# 1. Source Rewriters (producing 100% self-contained joint_engine/*.py)
# ============================================================================

def _render_modifiers_py() -> str:
    src = (PROJECT_ROOT / "stellalab" / "modifiers.py").read_text(encoding="utf-8")
    obj_src = (PROJECT_ROOT / "stellalab" / "objectives.py").read_text(encoding="utf-8")
    budget_cls = _extract_source_slice(
        obj_src, "@dataclass(frozen=True)\nclass ModifierBudget:", "@dataclass(frozen=True)\nclass TieredObjectiveConfig:"
    ).strip()
    items_fn = _extract_source_slice(
        obj_src, "def items_from_state(", "def estimate_build_score("
    ).strip()
    return src.rstrip() + "\n\n\n" + budget_cls + "\n\n\n" + items_fn + "\n"


def _render_objectives_py() -> str:
    src = (PROJECT_ROOT / "stellalab" / "objectives.py").read_text(encoding="utf-8")
    # Deduplicate ModifierBudget and items_from_state so isinstance matches .modifiers everywhere
    src = src.replace(
        "    MAX_POTENTIAL_LEVEL,\n",
        "    MAX_POTENTIAL_LEVEL,\n    ModifierBudget,\n",
    )
    src = src.replace(
        "    extract_concerto_tables,\n",
        "    extract_concerto_tables,\n    items_from_state,\n",
    )
    budget_block = _extract_source_slice(
        src, "@dataclass(frozen=True)\nclass ModifierBudget:", "@dataclass(frozen=True)\nclass TieredObjectiveConfig:"
    )
    items_block = _extract_source_slice(
        src, "def items_from_state(", "def estimate_build_score("
    )
    src = src.replace(budget_block, "")
    src = src.replace(items_block, "")
    return src


def _render_event_parity_py() -> str:
    src = (PROJECT_ROOT / "stellalab" / "event_parity.py").read_text(encoding="utf-8")
    src = src.replace("<MaaStellaSora>/agent/custom/climb_tower_neural/", "climb_tower_neural/")
    return src


def _render_f20_exact_py() -> str:
    src = (PROJECT_ROOT / "stellalab" / "f20_exact.py").read_text(encoding="utf-8")
    src = src.replace("不引入 `torch`", "零外部框架依赖")
    return src


def _render_tiny_rollout_py() -> str:
    src = (PROJECT_ROOT / "stellalab" / "tiny_rollout.py").read_text(encoding="utf-8")
    # 1. Strip everything from lazy PyTorch section onward
    cut_marker = "# Lazy PyTorch Model Definitions"
    cut_idx = src.find(cut_marker)
    if cut_idx < 0:
        raise RuntimeError("Could not locate lazy PyTorch section marker in tiny_rollout.py")
    # Step back to the preceding separator line
    sep_idx = src.rfind("# ===", 0, cut_idx)
    body = src[: (sep_idx if sep_idx >= 0 else cut_idx)].rstrip()

    # 2. Replace relative imports from .batch_policy and .features_joint with inline NumPy ops + .features
    old_imports = _extract_source_slice(
        body,
        "from .batch_policy import (",
        "PURE_STATE_DIM = 809",
    )
    inline_helpers = textwrap.dedent(
        """\
        from .features import COND_ACTION_DIM, COND_STATE_DIM


        def _silu_inplace(x: np.ndarray) -> np.ndarray:
            t = x * np.float32(0.5)
            np.tanh(t, out=t)
            t += np.float32(1.0)
            t *= np.float32(0.5)
            x *= t
            return x


        def _sigmoid(x: np.ndarray) -> np.ndarray:
            y = x * np.float32(0.5)
            np.tanh(y, out=y)
            y += np.float32(1.0)
            y *= np.float32(0.5)
            return y


        def _layernorm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
            mean = x.mean(axis=-1, keepdims=True)
            xc = x - mean
            var = np.einsum("...i,...i->...", xc, xc)[..., None] * np.float32(1.0 / x.shape[-1])
            inv_std = np.float32(1.0) / np.sqrt(var + np.float32(eps))
            xc *= inv_std
            xc *= weight
            xc += bias
            return xc


        def _argmax_segmented(scores: np.ndarray, act_offsets: np.ndarray) -> np.ndarray:
            b = len(act_offsets) - 1
            out = np.empty(b, dtype=np.int64)
            if b > 0:
                counts = np.diff(act_offsets)
                first_c = int(counts[0])
                if first_c > 0 and bool(np.all(counts == first_c)):
                    return np.argmax(scores.reshape(b, first_c), axis=1).astype(np.int64)
                for i in range(b):
                    s = int(act_offsets[i])
                    e = int(act_offsets[i + 1])
                    out[i] = int(np.argmax(scores[s:e])) if e > s else 0
            return out


        class _SingleMenuBatch:
            __slots__ = ("pure_rows", "pure_offsets", "cond_state", "cond_actions", "joint_to_pure", "act_offsets")

            def __init__(self, feat: Mapping[str, np.ndarray]) -> None:
                pr = np.asarray(feat["pure_rows"], dtype=np.float32)
                cs = np.asarray(feat["cond_state"], dtype=np.float32)
                ca = np.asarray(feat["cond_actions"], dtype=np.float32)
                j2p = np.asarray(feat["joint_to_pure"], dtype=np.int64)
                self.pure_rows = pr
                self.pure_offsets = np.array([0, int(pr.shape[0])], dtype=np.int64)
                self.cond_state = cs[None, :] if cs.ndim == 1 else cs
                self.cond_actions = ca
                self.joint_to_pure = j2p
                self.act_offsets = np.array([0, int(ca.shape[0])], dtype=np.int64)


        def collate_encoded_menus(feats) -> _SingleMenuBatch:
            if len(feats) != 1:
                raise ValueError("Self-contained tiny_rollout collate_encoded_menus expects single menu")
            return _SingleMenuBatch(feats[0])


        """
    )
    body = body.replace(old_imports, inline_helpers, 1)

    # 3. Remove the .pt `import torch` branch inside export_tiny_to_npz
    pt_branch = _extract_source_slice(
        body,
        "        else:\n            import torch",
        "    elif hasattr(model_or_pt, \"state_dict\"):",
    )
    body = body.replace(
        pt_branch,
        "        else:\n"
        "            raise RuntimeError(\".pt checkpoints are unsupported in self-contained NumPy deployment; pass .npz\")\n",
        1,
    )

    # 4. Sanitize docstring references to torch / PyTorch / RolloutTinyNet
    doc_replacements = (
        ("zero-`torch`", "pure-NumPy"),
        ("Zero-`torch`", "Pure-NumPy"),
        ("NEVER imports `torch` (safe under zero-`torch` System Python 3.12 and verified `\"torch\" not in sys.modules`).",
         "100% pure-NumPy implementation with zero external ML framework dependencies."),
        ("`RolloutTinyNet` / `TinyFiLMResBlock` are lazily instantiated via PEP 562 `__getattr__` on demand.",
         "Self-contained CPU inference module for MaaStellaSora joint_engine."),
        ("Lazily imports `torch` only when given a PyTorch `nn.Module` or `.pt` file path.",
         "Accepts BatchedTinyRolloutPolicy, numpy parameter mappings, or .npz paths."),
        ("with zero `torch` dependency", "with pure NumPy"),
    )
    for old_s, new_s in doc_replacements:
        body = body.replace(old_s, new_s)

    exports = textwrap.dedent(
        """

        __all__ = [
            "BatchedTinyRolloutPolicy",
            "DEFAULT_TINY_ACT_BLOCKS",
            "DEFAULT_TINY_ACT_DIM",
            "DEFAULT_TINY_ACT_HIDDEN",
            "DEFAULT_TINY_AUX_HIDDEN",
            "DEFAULT_TINY_ROOT_BLOCKS",
            "DEFAULT_TINY_ROOT_DIM",
            "DEFAULT_TINY_ROOT_HIDDEN",
            "PURE_ACTION_DIM",
            "PURE_FEATURE_DIM",
            "PURE_STATE_DIM",
            "TINY_ARCH_VERSION",
            "TINY_EXPORT_FORMAT",
            "count_tiny_params",
            "export_tiny_to_npz",
        ]
        """
    )
    return body + "\n" + exports.lstrip("\n")


def _render_features_py() -> str:
    fj_src = (PROJECT_ROOT / "stellalab" / "features_joint.py").read_text(encoding="utf-8")
    # Reuse the exact canonical v4 helpers directly from stellalab/features_joint.py so zero drift occurs
    core_helpers = _extract_source_slice(
        fj_src,
        "def _compute_potential_brew_summary(",
        "def encode_joint_menu(",
    ).rstrip()

    header = textwrap.dedent(
        '''\
        """自包含纯 NumPy 条件化联合特征提取器（v4 172/88 维，前 148/68、160/76、160/80 维逐字节向后兼容）。

        100% 复用 MaaStellaSora 自带 `..critic` 模块与 `../data/note_rules.json`，零外部框架依赖、零外部路径依赖。
        """
        from __future__ import annotations

        from functools import lru_cache
        import json
        from pathlib import Path
        from types import SimpleNamespace
        from typing import Any, Mapping, Sequence

        import numpy as np

        from ..critic.environment import legal_actions as pure_legal_actions, sim as _critic_sim
        from ..critic.features import FEATURE_DIM, encode_actions as critic_encode_actions
        from ..deployment_preset import DeploymentPreset
        from .modifiers import (
            MAX_POTENTIAL_LEVEL,
            NOTE_IDS,
            NOTE_INDEX,
            ModifierBudget,
            extract_concerto_tables,
            items_from_state,
            optimize_notes_with_melody,
            optimize_potentials_with_brew,
            parse_maa_note_counts as parse_note_counts,
        )

        COND_STATE_DIM = 172
        COND_ACTION_DIM = 88

        ACTION_KIND_LIST = (
            "SELECT",
            "REROLL",
            "BUY",
            "BUY_NOTE",
            "ENHANCE",
            "RESTOCK",
            "LEAVE",
            "EVENT_OPTION",
            "SKIP_EVENT",
        )
        ACTION_KIND_INDEX = {k: i for i, k in enumerate(ACTION_KIND_LIST)}

        DEFAULT_NOTE_BASE_PRICE_PER_QTY = {
            5: 90,
            15: 400,
        }

        NOTE_NAMES_CN = {
            90011: "强攻之音",
            90012: "幸运之音",
            90013: "暴发之音",
            90014: "体力之音",
            90015: "专注之音",
            90016: "技巧之音",
            90017: "绝招之音",
            90018: "水之音",
            90019: "火之音",
            90020: "风之音",
            90021: "地之音",
            90022: "光之音",
            90023: "暗之音",
        }

        NOTE_NAMES_CN_DETAIL = {
            90011: "强攻之音",
            90012: "幸运之音(暴击)",
            90013: "暴发之音(暴伤)",
            90014: "体力之音",
            90015: "专注之音(普攻)",
            90016: "技巧之音(技伤)",
            90017: "绝招之音(必杀)",
            90018: "水之音",
            90019: "火之音",
            90020: "风之音",
            90021: "地之音",
            90022: "光之音",
            90023: "暗之音",
        }

        MELODY_TO_NOTE_ID = {
            "melody_of_pummel": 90011,
            "melody_of_luck": 90012,
            "melody_of_burst": 90013,
            "melody_of_stamina": 90014,
            "melody_of_focus": 90015,
            "melody_of_skill": 90016,
            "melody_of_ultimate": 90017,
            "melody_of_aqua": 90018,
            "melody_of_ignis": 90019,
            "melody_of_ventus": 90020,
            "melody_of_terra": 90021,
            "melody_of_lux": 90022,
            "melody_of_umbra": 90023,
        }
        NOTE_ID_TO_MELODY = {v: k for k, v in MELODY_TO_NOTE_ID.items()}

        TOWER_ELEMENT_NOTE_IDS: dict[str, tuple[int, ...]] = {
            "light_earth": (90021, 90022),
            "光土": (90021, 90022),
            "water_wind": (90018, 90020),
            "水风": (90018, 90020),
            "fire_dark": (90019, 90023),
            "火暗": (90019, 90023),
        }

        _DEFAULT_NOTE_RULES_PATH = Path(__file__).resolve().parent.parent / "data" / "note_rules.json"


        @lru_cache(maxsize=4)
        def load_note_rules_db(rules_path: str | None = None) -> dict[str, Any]:
            path = Path(rules_path) if rules_path else _DEFAULT_NOTE_RULES_PATH
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
            discs_by_id = {int(d["id"]): d for d in raw.get("discs", [])}
            return {
                "raw": raw,
                "discs": discs_by_id,
                "concerto_groups": raw.get("concerto_groups", {}),
                "concerto_names": raw.get("concerto_names", {}),
            }


        class MaaNoteRules:
            """用 MaaStellaSora 自带 data/note_rules.json 构造的轻量音符规则对象（含 concerto_levels）。"""

            def __init__(self, rules_path: str | None = None) -> None:
                self.rules_path = str(rules_path) if rules_path else None
                db = load_note_rules_db(self.rules_path)
                self.discs: dict[int, dict[str, Any]] = {
                    int(did): dict(disc) for did, disc in db["discs"].items()
                }
                secondary_by_group: dict[int, tuple[dict[str, Any], ...]] = {}
                for gid_str, tiers in db["concerto_groups"].items():
                    gid = int(gid_str)
                    rows = []
                    for t in tiers:
                        lv = int(t.get("level", 0))
                        if lv <= 0:
                            continue
                        need_ids = {
                            MELODY_TO_NOTE_ID[m]: int(cnt)
                            for m, cnt in t.get("need", {}).items()
                            if m in MELODY_TO_NOTE_ID and int(cnt) > 0
                        }
                        rows.append({"level": lv, "need": need_ids, "score": int(t.get("score", 0))})
                    secondary_by_group[gid] = tuple(sorted(rows, key=lambda r: r["level"]))
                self.secondary_by_group = secondary_by_group

            def drop_pool(self, setup: Any) -> tuple[int, ...]:
                tower = getattr(setup, "tower", "light_earth")
                elements = TOWER_ELEMENT_NOTE_IDS.get(str(tower), ())
                lead_el = getattr(setup, "lead_element", None)
                if lead_el is not None:
                    eet_to_nid = {1: 90018, 2: 90019, 3: 90021, 4: 90020, 5: 90022, 6: 90023}
                    el_nid = eet_to_nid.get(int(lead_el), int(lead_el))
                    if el_nid in elements:
                        elements = (el_nid,)
                return tuple(range(90011, 90018)) + elements

            def concerto_levels(
                self, notes: Sequence[int], main_disc_ids: Sequence[int]
            ) -> tuple[dict[str, Any], ...]:
                levels: list[dict[str, Any]] = []
                for disc_id in main_disc_ids:
                    disc = self.discs.get(int(disc_id))
                    if disc is None:
                        continue
                    for group_id in disc.get("secondary_group_ids", ()):
                        gid = int(group_id)
                        eligible = [
                            row
                            for row in self.secondary_by_group.get(gid, ())
                            if all(notes[NOTE_INDEX[int(n)]] >= cnt for n, cnt in row["need"].items())
                        ]
                        best = max(eligible, key=lambda item: item["level"], default=None)
                        levels.append(
                            {
                                "disc_id": int(disc_id),
                                "group_id": gid,
                                "secondary_id": None if best is None else best.get("id"),
                                "level": 0 if best is None else int(best["level"]),
                                "score": 0 if best is None else int(best["score"]),
                            }
                        )
                return tuple(levels)


        @lru_cache(maxsize=2)
        def get_default_note_rules(rules_path: str | None = None) -> MaaNoteRules:
            return MaaNoteRules(rules_path=rules_path)


        def extract_disc_ids(main_discs: Sequence[Any] | None) -> tuple[int, ...]:
            if not main_discs:
                return ()
            ids: list[int] = []
            for d in main_discs:
                if isinstance(d, (int, np.integer)) and not isinstance(d, bool):
                    ids.append(int(d))
                elif isinstance(d, Mapping):
                    did = d.get("id")
                    if did is None:
                        did = d.get("disc_id")
                    if did is not None:
                        ids.append(int(did))
            return tuple(ids[:3])


        def build_shop_goods(visible_items: Sequence[Mapping[str, Any]] | None) -> tuple[tuple[Any, ...], dict[int, int]]:
            if not visible_items:
                return (), {}
            goods = []
            slot_to_sid: dict[int, int] = {}
            sid = 0
            for item in visible_items:
                if item.get("bought", False):
                    continue
                iname = str(item.get("internal_name", ""))
                price = int(item.get("price", 0))
                qty = int(item.get("quantity", 5 if iname in MELODY_TO_NOTE_ID else 1))
                ui_slot = int(item.get("slot", sid + 1))
                nid = MELODY_TO_NOTE_ID.get(iname)
                if nid is not None:
                    if price <= 0:
                        continue
                    base_price = max(
                        price,
                        DEFAULT_NOTE_BASE_PRICE_PER_QTY.get(qty, max(price, int(qty * 18))),
                    )
                    goods.append(
                        SimpleNamespace(
                            sid=sid,
                            slot_id=sid,
                            ui_slot=ui_slot,
                            type="note",
                            note_id=nid,
                            quantity=qty,
                            price=price,
                            base_price=base_price,
                            bought=False,
                            purchased=False,
                            role=0,
                        )
                    )
                    slot_to_sid[ui_slot] = sid
                    sid += 1
                else:
                    drink_kind = "specified_drink" if item.get("trekker_specified", False) else "drink"
                    role = 2 if item.get("trekker_specified", False) else 1
                    goods.append(
                        SimpleNamespace(
                            sid=sid,
                            slot_id=sid,
                            ui_slot=ui_slot,
                            type=drink_kind,
                            note_id=0,
                            quantity=qty,
                            price=price,
                            base_price=price,
                            bought=False,
                            purchased=False,
                            role=role,
                        )
                    )
                    slot_to_sid[ui_slot] = sid
                    sid += 1
            return tuple(goods), slot_to_sid


        def _deployment_preset_for_state(core_state, preset=None) -> DeploymentPreset:
            if preset is not None:
                if getattr(preset, "deployment_only", False):
                    return preset
                return DeploymentPreset(getattr(preset, "name", "joint_preset"), preset.pools)
            buckets = [list(p) for p in core_state.pools]
            for role, quality, target, _level, count in core_state.H:
                pi = 2 * (int(role) - 1) + int(quality) - 1
                buckets[pi].extend([int(target)] * int(count))
            return DeploymentPreset("joint_flex", tuple(tuple(b) for b in buckets))


        def encode_pure_actions(core_state, pure_actions, preset=None) -> np.ndarray:
            pure_actions = tuple(pure_actions)
            if not pure_actions:
                return np.empty((0, FEATURE_DIM), dtype=np.float32)
            dep_preset = _deployment_preset_for_state(core_state, preset)
            return critic_encode_actions(core_state, pure_actions, dep_preset)


        def _compute_shop_economy(core, note_meta: dict) -> dict[str, float]:
            route = _critic_sim.ROUTE
            prices = _critic_sim.PRICES
            drink_prices = _critic_sim.DRINK_PRICES

            phase = core.phase
            src = getattr(core, "source", None)
            in_shop_or_shop_page = bool(
                phase == "SHOP"
                or (
                    phase in ("PAGE", "ENHANCE_PAGE")
                    and src is not None
                    and getattr(src, "returnPhase", None) == "SHOP"
                )
            )
            start_idx = max(0, int(core.node) - 1)
            future_route = route[start_idx:]
            future_shops = sum(1 for kind, _fl, _arg in future_route if kind == "SHOP")

            if in_shop_or_shop_page:
                shops_remaining = min(4, 1 + future_shops)
                battle_coins_before_next_shop = 0.0
            else:
                shops_remaining = min(4, future_shops)
                if future_shops > 0:
                    bc = 0.0
                    for kind, _fl, arg in future_route:
                        if kind == "SHOP":
                            break
                        if kind == "BATTLE":
                            bc += float(arg)
                    battle_coins_before_next_shop = bc
                else:
                    battle_coins_before_next_shop = 0.0

            if in_shop_or_shop_page:
                paid_idx = min(max(int(getattr(core, "paidIndex", 0)), 0), 3)
                shop_enhance_reserve = float(sum(prices[k] for k in range(paid_idx, 3)))
                stock = getattr(core, "stock", ((0,), (0, 0, 0)))
                drink_res = sum(float(drink_prices[j]) * int(stock[1][j]) for j in range(3))
                if int(stock[0][0]) > 0:
                    drink_res += 100.0
                shop_drink_reserve = float(min(500.0, drink_res))
            elif shops_remaining > 0:
                shop_enhance_reserve = 360.0
                shop_drink_reserve = 300.0
            else:
                shop_enhance_reserve = 0.0
                shop_drink_reserve = 0.0

            note_reserve = (
                144.0
                if (not note_meta["mel_res"].all_lv1_after and shops_remaining > 0)
                else 0.0
            )
            safe_reserve = shop_enhance_reserve + shop_drink_reserve + note_reserve
            projected_shop_coins = float(core.coins) + battle_coins_before_next_shop

            return {
                "in_shop_or_shop_page": float(in_shop_or_shop_page),
                "battle_coins_before_next_shop": float(battle_coins_before_next_shop),
                "shops_remaining": float(shops_remaining),
                "shop_enhance_reserve": float(shop_enhance_reserve),
                "shop_drink_reserve": float(shop_drink_reserve),
                "note_reserve": float(note_reserve),
                "safe_reserve": float(safe_reserve),
                "projected_shop_coins": float(projected_shop_coins),
            }
        '''
    )

    encode_fn = textwrap.dedent(
        '''\


        def encode_joint_menu(
            state,
            actions: Sequence,
            rules,
            budget: ModifierBudget,
            *,
            preset=None,
            pure_legal_actions_fn=None,
        ) -> dict[str, np.ndarray]:
            """将 JointState 及其合法动作列表编码为 v4 统一张量包（172/88 维，前 148/68 与 160/80 逐维兼容）。"""
            core = state.core
            actions = tuple(actions)
            if pure_legal_actions_fn is None:
                pure_legal_actions_fn = pure_legal_actions

            pure_acts = tuple(pure_legal_actions_fn(core))
            if pure_acts:
                pure_rows = encode_pure_actions(core, pure_acts, preset=preset)
            else:
                pure_rows = np.zeros((1, FEATURE_DIM), dtype=np.float32)

            pure_idx_by_sig = {(a.kind, a.index, a.price, a.type): i for i, a in enumerate(pure_acts)}
            joint_to_pure = np.full(len(actions), -1, dtype=np.int64)
            for i, a in enumerate(actions):
                joint_to_pure[i] = pure_idx_by_sig.get((a.kind, a.index, a.price, a.type), -1)

            p_norm, n_norm = budget.as_condition_vector()
            cond_flags = np.array(
                [p_norm, n_norm, float(budget.pot_budget > 0), float(budget.note_budget > 0)],
                dtype=np.float32,
            )
            pot_vec, pot_meta = _compute_potential_brew_summary(core.H, core.pools, budget.pot_budget)
            note_vec, note_meta = _compute_note_concerto_summary(state.notes, state.setup, rules, budget.note_budget)

            misc = np.zeros(32, dtype=np.float32)
            misc[0] = core.floor / 20.0
            misc[1] = core.node / 46.0
            misc[2] = (20 - core.floor) / 20.0
            misc[3] = core.shopOrdinal / 4.0
            misc[4] = np.clip(core.coins / 2000.0, -1.0, 4.0)
            misc[5] = float(core.freeEnhance)
            misc[6] = core.restocks / 2.0
            misc[7] = float(core.phase == "PAGE")
            misc[8] = float(core.phase == "ENHANCE_PAGE")
            misc[9] = float(core.phase == "SHOP")
            misc[10] = float(core.phase == "EVENT")
            misc[11] = float(core.floor >= 19)

            note_goods = [g for g in state.goods if g.type == "note"]
            drink_goods = [g for g in state.goods if g.type != "note"]
            misc[12] = len(note_goods) / 8.0
            misc[13] = len(drink_goods) / 6.0
            if note_goods:
                helpful_cnt = 0
                min_helpful_price = 9999
                for g in note_goods:
                    ni = NOTE_INDEX[g.note_id]
                    if note_meta["lv1_deficit"][ni] > 0:
                        helpful_cnt += 1
                        min_helpful_price = min(min_helpful_price, g.price)
                misc[14] = helpful_cnt / 6.0
                misc[15] = (min_helpful_price / 500.0) if min_helpful_price < 9999 else 1.0

            misc[16] = float(pot_meta["role_learned"][0] >= 8)
            misc[17] = float(pot_meta["role_learned"][1] >= 7)
            misc[18] = float(pot_meta["role_learned"][2] >= 7)
            misc[19] = float(pot_meta["brew_res"].all_must6_maxed_after and note_meta["mel_res"].all_lv1_after)

            lv1_def = note_meta["lv1_deficit"]
            for g in note_goods:
                ni = NOTE_INDEX[g.note_id]
                if lv1_def[ni] > 0 and core.coins >= g.price:
                    misc[20] += min(g.quantity, lv1_def[ni]) / 20.0
                    misc[21] += float(g.quantity >= 15) / 2.0
            misc[22] = sum(pot_meta["role_maxed"]) / 20.0
            misc[23] = (core.cap - sum(min(r[2], r[3]) * r[4] for r in core.H)) / max(1.0, float(core.cap))

            req_mask = note_meta["demand_freq"] > 0
            notes_np = np.asarray(state.notes, dtype=np.float32)
            req_sum = float(notes_np[req_mask].sum())
            nonreq_sum = float(notes_np[~req_mask].sum())
            misc[24] = req_sum / 150.0
            misc[25] = nonreq_sum / 100.0
            misc[26] = nonreq_sum / max(1.0, req_sum + nonreq_sum)
            misc[27] = float(core.coins >= 400)
            misc[28] = float(core.coins >= 200)
            misc[29] = float(core.coins >= 100)
            misc[30] = float(pot_meta["m6_unacq"] == 0 and pot_meta["m6_unlocked_def"] <= budget.pot_budget)
            misc[31] = float(note_meta["mel_res"].all_lv1_after)

            econ = _compute_shop_economy(core, note_meta)
            shops_remaining = econ["shops_remaining"]
            safe_reserve = econ["safe_reserve"]
            projected_shop_coins = econ["projected_shop_coins"]
            src = getattr(core, "source", None)
            page_is_ordinary_pool = float(
                core.phase == "PAGE" and (src is None or getattr(src, "roleMode", "any") == "any")
            )
            page_is_targeted_pool = float(
                core.phase == "PAGE"
                and src is not None
                and getattr(src, "roleMode", None) in ("main", "bound")
            )
            page_is_rare_pool = float(
                core.phase == "PAGE" and src is not None and getattr(src, "rarity", None) == "rare"
            )
            econ_vec = np.array(
                [
                    econ["in_shop_or_shop_page"],
                    shops_remaining / 4.0,
                    float(core.floor >= 13 and shops_remaining > 0),
                    econ["battle_coins_before_next_shop"] / 1000.0,
                    float(np.clip(projected_shop_coins / 2000.0, -1.0, 4.0)),
                    econ["shop_enhance_reserve"] / 500.0,
                    econ["shop_drink_reserve"] / 500.0,
                    safe_reserve / 1000.0,
                    float(np.clip((projected_shop_coins - safe_reserve) / 1000.0, -1.0, 2.0)),
                    page_is_ordinary_pool,
                    page_is_targeted_pool,
                    page_is_rare_pool,
                ],
                dtype=np.float32,
            )

            cs_tail, ca_tail = _compute_v4_mechanism_tail(
                state,
                actions,
                pot_meta["role_learned"],
                pot_meta["role_m6_unacq"],
                pot_meta["lead_unmaxed_u"],
            )
            cond_state = np.concatenate([cond_flags, pot_vec, note_vec, misc, econ_vec, cs_tail])
            assert cond_state.shape == (COND_STATE_DIM,), cond_state.shape

            cond_actions = np.zeros((len(actions), COND_ACTION_DIM), dtype=np.float32)
            if len(actions) > 0:
                cond_actions[:, 80:88] = ca_tail

            goods_by_sid = {g.sid: g for g in state.goods}
            goods_by_ui_slot = {
                getattr(g, "ui_slot", g.sid + 1): g for g in state.goods if g.type == "note"
            }
            groups = note_meta["groups"]
            cur_mel = note_meta["mel_res"]
            cur_brew = pot_meta["brew_res"]

            offer_has_useful = False
            if getattr(core, "offer", None):
                need_bb = budget.pot_budget > 0 and pot_meta["m6_unlocked_def"] > pot_meta["waste_bloodbag"]
                for _is_new, _role, _quality, target, old_lv, new_lv, _pool_idx in core.offer:
                    if target == MAX_POTENTIAL_LEVEL and old_lv < MAX_POTENTIAL_LEVEL:
                        offer_has_useful = True
                        break
                    eff_gain = min(target, new_lv) - min(target, old_lv)
                    if 0 < target < MAX_POTENTIAL_LEVEL and eff_gain > 0 and (target >= 4 or eff_gain >= 2):
                        offer_has_useful = True
                        break
                    if need_bb:
                        is_waste = target == 0
                        old_bb = max(0, old_lv - 1) if is_waste else max(0, old_lv - target)
                        new_bb = max(0, new_lv - 1) if is_waste else max(0, new_lv - target)
                        if new_bb > old_bb:
                            offer_has_useful = True
                            break

            for i, a in enumerate(actions):
                row = cond_actions[i]
                k_idx = ACTION_KIND_INDEX.get(a.kind, 0)
                row[k_idx] = 1.0
                row[9] = float(joint_to_pure[i] >= 0)
                row[10] = a.price / 500.0
                row[11] = (core.coins - a.price) / 2000.0
                row[12] = float(a.price == 0)
                row[13] = p_norm
                row[14] = n_norm

                if a.kind == "SELECT" and 1 <= a.index <= len(core.offer):
                    is_new, role, quality, target, old_lv, new_lv, _pool_idx = core.offer[a.index - 1]
                    gain_lv = new_lv - old_lv
                    is_must6 = (target == MAX_POTENTIAL_LEVEL)
                    is_sec = (0 < target < MAX_POTENTIAL_LEVEL)
                    is_waste = (target == 0)
                    row[15] = float(is_new)
                    row[16] = float(is_must6)
                    row[17] = float(is_sec)
                    row[18] = float(is_waste)
                    row[19] = float(is_must6 and old_lv == 0)
                    row[20] = float(is_must6 and new_lv >= MAX_POTENTIAL_LEVEL)
                    row[21] = (min(target, new_lv) - min(target, old_lv)) / 6.0
                    row[22] = gain_lv / 6.0
                    row[23] = old_lv / 6.0
                    row[24] = new_lv / 6.0
                    old_bb = max(0, old_lv - 1) if is_waste else max(0, old_lv - target)
                    new_bb = max(0, new_lv - 1) if is_waste else max(0, new_lv - target)
                    bb_gain = max(0, new_bb - old_bb)
                    row[25] = bb_gain / 5.0
                    row[26] = (bb_gain / 5.0) * p_norm * float(pot_meta["m6_unlocked_def"] > pot_meta["waste_bloodbag"])
                    row[27] = float(role == 1)
                    row[28] = float(role == 2)
                    row[29] = float(role == 3)
                    row[30] = float(quality == 1)
                    cap_slots = 8 if role == 1 else 7
                    cur_slots = pot_meta["role_learned"][role - 1]
                    row[31] = float(is_new and (cur_slots + 1 == cap_slots))
                    row[32] = float(is_new and (cur_slots >= cap_slots))
                    row[33] = float(not is_must6 and cur_brew.all_must6_maxed_after)
                    row[34] = float(is_must6 and not cur_brew.all_must6_maxed_after)
                    m6_unacq_r = pot_meta["role_m6_unacq"][role - 1]
                    rem_pool_r = len(core.pools[2 * (role - 1)]) + len(core.pools[2 * (role - 1) + 1])
                    row[76] = (
                        (cap_slots - (cur_slots + int(is_new)))
                        - (m6_unacq_r - int(is_must6 and old_lv == 0))
                    ) / 8.0
                    row[77] = float(
                        bool(is_new) and (not is_must6) and (cap_slots - (cur_slots + 1)) < m6_unacq_r
                    )
                    row[78] = float(
                        bool(is_new)
                        and (not is_must6)
                        and m6_unacq_r > 0
                        and (cap_slots - (cur_slots + 1)) == m6_unacq_r
                    )
                    row[79] = m6_unacq_r / max(1.0, float(rem_pool_r))

                elif a.kind == "BUY_NOTE":
                    good = goods_by_sid.get(a.index - 1)
                    if good is None or good.type != "note":
                        key = getattr(a, "key", "") or ""
                        if key.startswith("shop_note_slot_"):
                            try:
                                good = goods_by_ui_slot.get(int(key.split("_")[-1]))
                            except ValueError:
                                good = None
                        if (good is None or good.type != "note") and getattr(a, "type", 0) in NOTE_INDEX:
                            good = next(
                                (g for g in note_goods if g.note_id == a.type and g.price == a.price),
                                None,
                            )
                    if good is not None and good.type == "note":
                        ni = NOTE_INDEX[good.note_id]
                        qty = good.quantity
                        n_after = list(state.notes)
                        n_after[ni] += qty
                        mel_after = optimize_notes_with_melody(n_after, groups, budget=budget.note_budget)
                        d_lv1_raw = mel_after.lv1_count_before - cur_mel.lv1_count_before
                        d_lv1_mod = mel_after.lv1_count_after - cur_mel.lv1_count_after
                        d_sum_raw = sum(mel_after.concerto_levels_before) - sum(cur_mel.concerto_levels_before)
                        d_sum_mod = sum(mel_after.concerto_levels_after) - sum(cur_mel.concerto_levels_after)
                        d_moved = cur_mel.notes_moved - mel_after.notes_moved
                        def_before = float(note_meta["lv1_deficit"][ni])
                        def_reduced = min(def_before, float(qty))
                        row[35] = qty / 15.0
                        row[36] = float(good.price < good.base_price)
                        row[37] = (good.base_price - good.price) / max(1.0, float(good.base_price))
                        row[38] = note_meta["demand_freq"][ni] / 6.0
                        row[39] = def_before / 20.0
                        row[40] = def_reduced / 15.0
                        row[41] = d_lv1_raw / 3.0
                        row[42] = d_lv1_mod / 3.0
                        row[43] = float(mel_after.all_lv1_after and not cur_mel.all_lv1_after)
                        row[44] = d_sum_raw / 4.0
                        row[45] = d_sum_mod / 4.0
                        row[46] = d_moved / 15.0
                        row[47] = float(cur_mel.all_lv1_after)
                        row[48] = float(good.note_id in (90016, 90022, 90012))
                        row[49] = state.notes[ni] / 60.0
                        row[50] = (d_lv1_mod * 100.0) / max(50.0, float(good.price))
                        row[51] = (d_sum_mod * 100.0) / max(50.0, float(good.price))
                        row[52] = (def_reduced * 10.0) / max(50.0, float(good.price))

                elif a.kind == "EVENT_OPTION":
                    opt = a.index
                    row[55] = float(opt == 10502)
                    row[56] = float(opt == 10301)
                    row[57] = float(opt == 10401)
                    row[58] = float(10701 <= opt <= 10707 or 10801 <= opt <= 10807)
                    row[59] = float(opt in (10708, 10808, 11403, 12001, 12002, 12702))
                    if 10701 <= opt <= 10707 or 10801 <= opt <= 10807:
                        nid = 90010 + (opt % 100)
                        ni = NOTE_INDEX[nid]
                        qty = 5 if opt < 10800 else 10
                        n_after = list(state.notes)
                        n_after[ni] += qty
                        mel_after = optimize_notes_with_melody(n_after, groups, budget=budget.note_budget)
                        row[60] = (mel_after.lv1_count_after - cur_mel.lv1_count_after) / 3.0
                        row[61] = (sum(mel_after.concerto_levels_after) - sum(cur_mel.concerto_levels_after)) / 4.0
                        row[62] = min(float(note_meta["lv1_deficit"][ni]), float(qty)) / 10.0
                    if opt in (10301, 10401):
                        pay_n = 5.0 if opt == 10301 else 10.0
                        row[63] = float(note_meta["total_lv1_surplus"] >= pay_n + 5.0)
                        row[64] = np.clip((note_meta["total_lv1_surplus"] - pay_n) / 30.0, -1.0, 2.0)

                elif a.kind == "BUY":
                    row[65] = float(a.type == 2)
                    row[66] = float(a.type == 1)
                    row[67] = float(pot_meta["m6_unacq"] > 0)
                elif a.kind == "ENHANCE":
                    row[65] = float(pot_meta["m6_unlocked_def"] > budget.pot_budget)
                    row[66] = float(core.freeEnhance)
                elif a.kind == "RESTOCK":
                    row[65] = float(not cur_mel.all_lv1_after)
                    row[66] = float(not cur_brew.all_must6_maxed_after)
                    row[67] = float(core.floor >= 19)

                coins_after_proj = projected_shop_coins - float(a.price)
                breaches_safe = bool(a.price > 0 and shops_remaining > 0 and coins_after_proj < safe_reserve)
                row[68] = float(np.clip((coins_after_proj - safe_reserve) / 1000.0, -1.0, 2.0))
                row[69] = float(breaches_safe)
                row[70] = float(breaches_safe and core.floor >= 13)
                if a.kind == "REROLL":
                    row[71] = float(page_is_ordinary_pool > 0.5)
                    row[72] = float(page_is_targeted_pool > 0.5)
                    row[73] = ((core.floor - 11) / 9.0) if core.floor >= 12 else 0.0
                    row[74] = (
                        float(np.clip((safe_reserve - coins_after_proj) / max(100.0, safe_reserve), 0.0, 1.5))
                        if shops_remaining > 0
                        else 0.0
                    )
                    row[75] = float(offer_has_useful)

            return {
                "pure_rows": pure_rows,
                "joint_to_pure": joint_to_pure,
                "cond_state": cond_state,
                "cond_actions": cond_actions,
            }


        def make_joint_state_view(
            core_state,
            *,
            note_context: Mapping[str, Any] | None = None,
            visible_items: Sequence[Mapping[str, Any]] | None = None,
            rules: MaaNoteRules | None = None,
        ):
            nc = note_context if isinstance(note_context, Mapping) else {}
            notes = parse_note_counts(nc)
            raw_discs = extract_disc_ids(nc.get("main_discs"))
            use_rules = rules if rules is not None else get_default_note_rules()
            known_discs = getattr(use_rules, "discs", None)
            disc_ids = tuple(d for d in raw_discs if d in known_discs) if known_discs is not None else raw_discs
            tower = nc.get("tower") or "light_earth"
            lead_element = nc.get("lead_element")
            items = visible_items if visible_items is not None else nc.get("visible_items")
            c_phase = str(getattr(core_state, "phase", ""))
            c_src = getattr(core_state, "source", None)
            keep_shop_shelf = bool(
                c_phase == "SHOP"
                or (
                    c_phase in ("PAGE", "ENHANCE_PAGE")
                    and c_src is not None
                    and str(getattr(c_src, "returnPhase", "")) == "SHOP"
                )
            )
            goods, _ = build_shop_goods(items) if keep_shop_shelf else ((), {})
            setup = SimpleNamespace(
                tower=tower,
                main_disc_ids=disc_ids,
                main_discs=disc_ids,
                lead_element=lead_element,
            )
            return SimpleNamespace(
                core=core_state,
                notes=notes,
                setup=setup,
                goods=goods,
                shop_note_goods=tuple(g for g in goods if g.type == "note"),
            )
        '''
    )
    return header.rstrip() + "\n\n\n" + core_helpers + encode_fn


def _render_policy_py() -> str:
    return textwrap.dedent(
        '''\
        """自包含纯 NumPy 条件化联合抓牌推理引擎（兼容 v1 148/68、v2/RSI 160/80 与 v4 172/88 双阶段门控头）。

        直接复用 MaaStellaSora 自带的 `..critic._projection.PublicProjector` 与
        `..critic._tail_projection.{tail_domain, tail_features}`，零外部框架、零外部路径依赖。
        """
        from __future__ import annotations

        import json
        from pathlib import Path
        from typing import Any, Mapping, Sequence

        import numpy as np

        from ..critic._projection import PublicProjector
        from ..critic._tail_projection import tail_domain, tail_features
        from .features import encode_joint_menu, get_default_note_rules, make_joint_state_view
        from .modifiers import ModifierBudget, extract_concerto_tables

        EXPORT_FORMAT_VERSION = "stella_cond_joint_numpy_v2"
        VALID_LOOKAHEAD_MODES = frozenset(
            ("off", "event_and_shop", "event_and_f20_shop", "event_only", "shop_only", "f20_shop_only")
        )


        def _silu(x: np.ndarray) -> np.ndarray:
            with np.errstate(over="ignore"):
                return x / (np.float32(1.0) + np.exp(-x))


        def _sigmoid(x: np.ndarray) -> np.ndarray:
            with np.errstate(over="ignore"):
                return np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(x, -40.0, 40.0)))


        def _layernorm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
            mean = x.mean(axis=-1, keepdims=True)
            var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
            return ((x - mean) / np.sqrt(var + np.float32(eps))) * weight + bias


        def _linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
            y = x @ weight.T
            if bias is not None:
                y = y + bias
            return y


        class NumpyConditionedJointPolicy:
            """纯 NumPy 条件化联合策略推理器（自动兼容 v1 148/68、v2/RSI 160/80 与 v4 172/88 双阶段门控头）。"""

            def __init__(self, params: Mapping[str, np.ndarray], metadata: Mapping[str, Any]):
                self.params = dict(params)
                self.metadata = dict(metadata)
                mk = self.metadata["model_kwargs"]
                self.width = int(mk["width"])
                self.state_blocks = int(mk["state_blocks"])
                self.action_blocks = int(mk["action_blocks"])

                self.projector = PublicProjector()
                self.tail_domain = tail_domain
                self.tail_features = tail_features
                self.max_coins = int(np.asarray(self.params["tail_action.max_coins_value"]).reshape(-1)[0])
                self.target_scale = np.float32(20.0)

                self.pure_root_dim = (
                    int(self.params["pure_core.structured_core.weights.root_projection_W"].shape[1])
                    if "pure_core.structured_core.weights.root_projection_W" in self.params
                    else 384
                )
                self.pure_action_dim = (
                    int(self.params["pure_core.structured_core.weights.action_2_W"].shape[0])
                    if "pure_core.structured_core.weights.action_2_W" in self.params
                    else 128
                )
                if "root_in.0.weight" in self.params:
                    inferred_state_dim = int(self.params["root_in.0.weight"].shape[1]) - self.pure_root_dim
                else:
                    inferred_state_dim = int(self.metadata.get("cond_state_dim", 148))
                if "action_in.0.weight" in self.params:
                    inferred_action_dim = (
                        int(self.params["action_in.0.weight"].shape[1]) - self.width - self.pure_action_dim - 2
                    )
                else:
                    inferred_action_dim = int(self.metadata.get("cond_action_dim", 68))

                self.cond_state_dim = int(inferred_state_dim)
                self.cond_action_dim = int(inferred_action_dim)
                self.dual_stage_head = "early_head_out.weight" in self.params

            def _align_cond_state(self, cond_state: np.ndarray) -> np.ndarray:
                cs = np.asarray(cond_state, dtype=np.float32)
                if cs.shape[0] > self.cond_state_dim:
                    return cs[: self.cond_state_dim]
                if cs.shape[0] < self.cond_state_dim:
                    out = np.zeros(self.cond_state_dim, dtype=np.float32)
                    out[: cs.shape[0]] = cs
                    return out
                return cs

            def _align_cond_actions(self, cond_actions: np.ndarray) -> np.ndarray:
                ca = np.asarray(cond_actions, dtype=np.float32)
                if ca.shape[1] > self.cond_action_dim:
                    return ca[:, : self.cond_action_dim]
                if ca.shape[1] < self.cond_action_dim:
                    out = np.zeros((ca.shape[0], self.cond_action_dim), dtype=np.float32)
                    out[:, : ca.shape[1]] = ca
                    return out
                return ca

            @classmethod
            def load(cls, npz_path: str | Path) -> "NumpyConditionedJointPolicy":
                with np.load(npz_path, allow_pickle=False) as data:
                    metadata = json.loads(data["__metadata__"].item())
                    params = {k: np.array(data[k], copy=True) for k in data.files if k != "__metadata__"}
                for v in params.values():
                    v.flags.writeable = False
                return cls(params, metadata)

            def _core_linear(self, name: str, x: np.ndarray) -> np.ndarray:
                w = self.params[f"pure_core.structured_core.weights.{name}_W"]
                b = self.params[f"pure_core.structured_core.weights.{name}_b"]
                return x @ w + b

            def _run_pure_numpy(self, pure_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                rows = np.asarray(pure_rows, dtype=np.float32)
                roles, global_, inventory = self.projector.roots(rows[:1])
                role = _silu(self._core_linear("role_0", roles))
                role = _silu(self._core_linear("role_1", role))
                tokens = np.concatenate((roles, role), axis=-1)

                enc_g = _silu(self._core_linear("global_0", global_))
                enc_g = _silu(self._core_linear("global_1", enc_g))
                ctx = np.concatenate((global_, enc_g, tokens.reshape(1, -1)), axis=-1)
                ctx = _silu(self._core_linear("context_0", ctx))
                ctx = _silu(self._core_linear("context_1", ctx))
                norm = ctx / np.sqrt(np.mean(ctx * ctx, axis=-1, keepdims=True) + np.float32(1e-6))
                norm = norm * self.params["pure_core.structured_core.weights.residual_gamma"]
                ctx = ctx + self._core_linear("residual_0_1", _silu(self._core_linear("residual_0_0", norm))) / np.float32(np.sqrt(2.0))
                packet = np.concatenate((ctx, global_, roles.reshape(1, -1)), axis=-1)
                root_proj = self._core_linear("root_projection", packet)
                offset = self._core_linear("offset_1", _silu(self._core_linear("offset_0", packet))).reshape(-1)

                projected = self.projector.actions(rows, roles, inventory)
                semantic, after, derived, selected, select, reward, terminal = projected
                own = tokens[0, selected] * select[:, None]
                act_pkt = np.concatenate((semantic, own, after, derived), axis=-1)
                hidden = _silu(root_proj + self._core_linear("action_projection", act_pkt))
                hidden = _silu(self._core_linear("action_0", hidden))
                hidden = _silu(self._core_linear("action_1", hidden))
                residual = self._core_linear("action_2", hidden).reshape(-1)

                base_q = (reward / self.target_scale + (~terminal) * (offset + residual)) * self.target_scale
                base_q = np.where(terminal, reward, base_q).astype(np.float32)

                actor_q = base_q.copy()
                if len(rows) > 0 and self.tail_domain(rows[0], self.max_coins):
                    global_tail, t_actions = self.tail_features(rows, roles, inventory, projected, self.projector)
                    t_pkt = np.concatenate(
                        (
                            np.broadcast_to(global_tail, (len(rows), global_tail.shape[-1])),
                            t_actions,
                            base_q[:, None] / self.target_scale,
                        ),
                        axis=-1,
                    )
                    t_h = _silu(_linear(t_pkt, self.params["tail_action.hidden.weight"], self.params["tail_action.hidden.bias"]))
                    t_corr = _linear(t_h, self.params["tail_action.out.weight"], self.params["tail_action.out.bias"]).reshape(-1)
                    actor_q = np.where(terminal, base_q, base_q + t_corr).astype(np.float32)

                return root_proj[0].astype(np.float32), hidden.astype(np.float32), actor_q.astype(np.float32)

            def _film_block(self, prefix: str, x: np.ndarray, cond: np.ndarray) -> np.ndarray:
                h = _layernorm(x, self.params[f"{prefix}.norm.weight"], self.params[f"{prefix}.norm.bias"])
                gb = _linear(cond, self.params[f"{prefix}.film.weight"], self.params[f"{prefix}.film.bias"])
                gamma, beta = np.split(gb, 2, axis=-1)
                h = h * (np.float32(1.0) + np.tanh(gamma)) + beta
                ff = _silu(_linear(h, self.params[f"{prefix}.fc1.weight"], self.params[f"{prefix}.fc1.bias"]))
                ff = _linear(ff, self.params[f"{prefix}.fc2.weight"], self.params[f"{prefix}.fc2.bias"])
                return x + ff

            def predict_encoded(self, feat: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
                pure_rows = feat["pure_rows"]
                j2p = feat["joint_to_pure"]
                cond_state = self._align_cond_state(feat["cond_state"])
                cond_actions = self._align_cond_actions(feat["cond_actions"])
                cond = cond_state[:4]

                root_proj, pure_act_hidden, pure_actor_q = self._run_pure_numpy(pure_rows)

                r = _silu(_linear(np.concatenate([root_proj, cond_state]), self.params["root_in.0.weight"], self.params["root_in.0.bias"]))
                r = _linear(r, self.params["root_in.2.weight"], self.params["root_in.2.bias"])
                for i in range(self.state_blocks):
                    r = self._film_block(f"root_blocks.{i}", r, cond)
                r = _layernorm(r, self.params["root_norm.weight"], self.params["root_norm.bias"])

                na = len(j2p)
                has_pure = j2p >= 0
                safe_idx = np.maximum(j2p, 0)
                gathered_q = np.where(has_pure, pure_actor_q[safe_idx], np.float32(0.0))
                gathered_h = np.where(has_pure[:, None], pure_act_hidden[safe_idx], np.float32(0.0))
                prior_feat = np.stack([gathered_q / np.float32(20.0), has_pure.astype(np.float32)], axis=-1)

                r_exp = np.broadcast_to(r[None, :], (na, r.shape[0]))
                a_in = np.concatenate([r_exp, gathered_h, prior_feat, cond_actions], axis=-1)
                a = _silu(_linear(a_in, self.params["action_in.0.weight"], self.params["action_in.0.bias"]))
                a = _linear(a, self.params["action_in.2.weight"], self.params["action_in.2.bias"])
                for i in range(self.action_blocks):
                    a = self._film_block(f"action_blocks.{i}", a, cond)
                a = _layernorm(a, self.params["action_norm.weight"], self.params["action_norm.bias"])

                vs_h = _silu(_linear(r, self.params["state_val_head.0.weight"], self.params["state_val_head.0.bias"]))
                v_state = np.float32(
                    _linear(vs_h, self.params["state_val_head.2.weight"], self.params["state_val_head.2.bias"]).reshape(-1)[0]
                )

                pure_cnt = max(1.0, float(has_pure.sum()))
                menu_base_q = float(gathered_q[has_pure].sum()) / pure_cnt if np.any(has_pure) else 0.0
                anchor_q = np.where(has_pure, gathered_q, np.float32(menu_base_q - 0.5)).astype(np.float32)
                anchor_mean = np.float32(anchor_q.mean()) if na > 0 else np.float32(0.0)
                anchor_adv = (anchor_q - anchor_mean).astype(np.float32)

                qh = _silu(_linear(a, self.params["q_head_hidden.weight"], self.params["q_head_hidden.bias"]))
                raw_delta = _linear(qh, self.params["q_head_out.weight"], self.params["q_head_out.bias"]).reshape(-1).astype(np.float32)
                if self.dual_stage_head:
                    sg_h = _silu(_linear(r, self.params["stage_gate.0.weight"], self.params["stage_gate.0.bias"]))
                    sg_logit = _linear(sg_h, self.params["stage_gate.2.weight"], self.params["stage_gate.2.bias"]).reshape(-1)[0]
                    g = np.float32(_sigmoid(np.asarray(sg_logit, dtype=np.float32)))
                    eh = _silu(_linear(a, self.params["early_head_hidden.weight"], self.params["early_head_hidden.bias"]))
                    raw_early = _linear(eh, self.params["early_head_out.weight"], self.params["early_head_out.bias"]).reshape(-1).astype(np.float32)
                    lh = _silu(_linear(a, self.params["late_head_hidden.weight"], self.params["late_head_hidden.bias"]))
                    raw_late = _linear(lh, self.params["late_head_out.weight"], self.params["late_head_out.bias"]).reshape(-1).astype(np.float32)
                    raw_delta = (raw_delta + g * raw_early + (np.float32(1.0) - g) * raw_late).astype(np.float32)

                delta_mean = np.float32(raw_delta.mean()) if na > 0 else np.float32(0.0)
                adv_delta = (raw_delta - delta_mean).astype(np.float32)

                p_scale = float(np.asarray(self.params["prior_scale"]).reshape(-1)[0])
                eff_scale = np.float32(np.clip(p_scale, 0.8, 5.0))
                q_total = (v_state + eff_scale * anchor_adv + adv_delta).astype(np.float32)

                sp_h = _silu(_linear(r, self.params["state_prob_head.0.weight"], self.params["state_prob_head.0.bias"]))
                state_logits = _linear(sp_h, self.params["state_prob_head.2.weight"], self.params["state_prob_head.2.bias"])
                ap_h = _silu(_linear(a, self.params["action_prob_head.0.weight"], self.params["action_prob_head.0.bias"]))
                action_logits = _linear(ap_h, self.params["action_prob_head.2.weight"], self.params["action_prob_head.2.bias"])

                return {
                    "q": q_total,
                    "v_state": v_state,
                    "adv_delta": adv_delta,
                    "delta_q": adv_delta,
                    "state_probs": _sigmoid(state_logits).astype(np.float32),
                    "action_probs": _sigmoid(action_logits).astype(np.float32),
                }

            def score_maa(
                self,
                core_state,
                actions: Sequence,
                *,
                preset=None,
                note_context: Mapping[str, Any] | None = None,
                visible_items: Sequence[Mapping[str, Any]] | None = None,
                pot_budget: int = 5,
                note_budget: int = 15,
                rules=None,
            ) -> dict[str, np.ndarray]:
                use_rules = rules if rules is not None else get_default_note_rules()
                joint_state = make_joint_state_view(
                    core_state,
                    note_context=note_context,
                    visible_items=visible_items,
                    rules=use_rules,
                )
                budget = ModifierBudget(pot_budget=int(pot_budget), note_budget=int(note_budget))
                feat = encode_joint_menu(joint_state, actions, use_rules, budget, preset=preset)
                return self.predict_encoded(feat)

            def decide_joint(
                self,
                state,
                actions: Sequence,
                rules=None,
                *,
                preset=None,
                pot_budget: int = 5,
                note_budget: int = 15,
                early_reset_floor: int = 11,
                early_reset_threshold: float = 0.05,
                prefer_grad_prob_weight: float = 0.0,
                enable_lookahead: bool = False,
                lookahead_mode: str = "event_and_f20_shop",
            ) -> dict[str, Any]:
                if lookahead_mode not in VALID_LOOKAHEAD_MODES:
                    raise ValueError(f"Unsupported lookahead_mode={lookahead_mode!r}")
                use_rules = rules if rules is not None else get_default_note_rules()
                budget = ModifierBudget(pot_budget=int(pot_budget), note_budget=int(note_budget))
                feat = encode_joint_menu(state, actions, use_rules, budget, preset=preset)
                pred = self.predict_encoded(feat)
                q = pred["q"]
                act_p_grad = pred["action_probs"][:, 0]
                score = q + float(prefer_grad_prob_weight) * (act_p_grad * 50.0)
                best_idx = int(np.argmax(score))
                sp = pred["state_probs"]
                floor = int(state.core.floor)
                should_reset = bool(floor >= early_reset_floor and float(sp[0]) < early_reset_threshold)
                return {
                    "action_index": best_idx,
                    "action": actions[best_idx],
                    "q_values": q.tolist(),
                    "best_q": float(q[best_idx]),
                    "p_grad": float(sp[0]),
                    "p_must6": float(sp[1]),
                    "p_conc1": float(sp[2]),
                    "best_action_p_grad": float(act_p_grad[best_idx]),
                    "early_reset_recommend": should_reset,
                    "floor": floor,
                    "budget": {"pot_budget": int(pot_budget), "note_budget": int(note_budget)},
                    "lookahead_used": False,
                    "lookahead_mode": lookahead_mode if enable_lookahead else "off",
                }
        '''
    )


def _render_native_sim_py() -> str:
    """将 stellalab/native_sim.py 重写为自包含 ABI v3 原生桥接层（含 TinyNNModel，无编译器回退、无外部路径）。"""
    src = (PROJECT_ROOT / "stellalab" / "native_sim.py").read_text(encoding="utf-8")

    # Extract canonical ctypes structs & constants cleanly from stellalab/native_sim.py
    consts_and_structs = _extract_source_slice(
        src,
        "EXPECTED_ABI_VERSION = 3",
        "# Library Loading & Auto-Build",
    ).rstrip()
    # Remove trailing comment separator line
    if consts_and_structs.endswith("# ============================================================================"):
        consts_and_structs = consts_and_structs.rsplit("# ===", 1)[0].rstrip()

    sig_fn = _extract_source_slice(
        src,
        "def _configure_signatures(",
        "def _load_lib_unlocked(",
    ).rstrip()

    packing_helpers = _extract_source_slice(
        src,
        "def _extract_setup_pools_and_concerto(",
        "# Incremental LRU cache for PublicNoteBelief",
    ).rstrip()

    pack_belief_fn = _extract_source_slice(
        src,
        "def _pack_belief_candidates(",
        "# ============================================================================\n# Public Python API: NativeBatchSim",
    ).rstrip()

    unpack_and_nn_pack = _extract_source_slice(
        src,
        "def _unpack_terminal_evals(",
        "@lru_cache(maxsize=1)\ndef _get_projector_tables()",
    ).rstrip()

    nn_pack_and_classes = _extract_source_slice(
        src,
        "def _pack_npz_weights(",
        None,
    ).rstrip()

    # Sanitize docstrings in extracted blocks (no external torch mentions)
    for bad, good in (
        ("（零 `torch` 依赖）", "（纯 NumPy 零外部框架依赖）"),
        ("零 PyTorch ", "纯 NumPy "),
    ):
        nn_pack_and_classes = nn_pack_and_classes.replace(bad, good)

    # Extract NativeBatchSim methods (from spawn_from_public_state through inspect_env)
    nbs_class_body = _extract_source_slice(
        src,
        "    @property\n    def batch_size(self) -> int:",
        "    def inspect_env(self, env_idx: int = 0)",
    ).rstrip()

    header = textwrap.dedent(
        '''\
        """自包含 C++17 ABI v3 全塔批量原生仿真与 AVX2+FMA 融合推理桥接层（支持 8.9M 双阶段 v4 与 0.55M Tiny-Net）。

        直接从同目录加载 `stella_sim_native.dll`（或 `libstella_sim_native.so`），仅依赖标准库、
        `numpy` 与本插件自带的 `..critic._projection`、`.modifiers`、`.objectives`。若缺失共享库，
        `is_native_sim_available()` 安全返回 `False` 供上层无感 fail-open 回退纯 NumPy 贪心推理。
        """
        from __future__ import annotations

        import ctypes
        from functools import lru_cache
        import json
        from pathlib import Path
        import platform
        import threading
        from typing import Any, Mapping, Sequence

        import numpy as np

        from ..critic._projection import PublicProjector
        from .modifiers import NOTE_IDS, NOTE_INDEX, ModifierBudget, extract_concerto_tables
        from .objectives import DEFAULT_UNIVERSAL_OBJECTIVE, TieredObjectiveConfig

        _LIB_DIR = Path(__file__).resolve().parent
        '''
    )

    loader_block = textwrap.dedent(
        '''\
        _LIB_LOCK = threading.Lock()
        _LIB: ctypes.CDLL | None = None
        _LIB_CHECKED: bool = False


        def native_sim_lib_path() -> Path:
            if platform.system() == "Windows":
                return _LIB_DIR / "stella_sim_native.dll"
            return _LIB_DIR / "libstella_sim_native.so"


        def _load_lib_unlocked(lib_path: Path | None = None) -> ctypes.CDLL | None:
            global _LIB, _LIB_CHECKED
            _LIB_CHECKED = True
            path = lib_path if lib_path is not None else native_sim_lib_path()
            if not path.is_file():
                _LIB = None
                return None
            try:
                lib = ctypes.CDLL(str(path))
                _configure_signatures(lib)
                if int(lib.stella_sim_abi_version()) != EXPECTED_ABI_VERSION:
                    _LIB = None
                    return None
                _LIB = lib
                return lib
            except (OSError, AttributeError, ValueError):
                _LIB = None
                return None


        def _get_lib() -> ctypes.CDLL | None:
            if _LIB_CHECKED:
                return _LIB
            with _LIB_LOCK:
                if _LIB_CHECKED:
                    return _LIB
                return _load_lib_unlocked()


        def reload_native_sim_lib(lib_path: Path | None = None) -> bool:
            global _LIB_CHECKED
            with _LIB_LOCK:
                _LIB_CHECKED = False
                return _load_lib_unlocked(lib_path) is not None


        def is_native_sim_available() -> bool:
            return _get_lib() is not None


        def _require_lib() -> ctypes.CDLL:
            lib = _get_lib()
            if lib is None:
                raise RuntimeError(f"Native simulator library unavailable at {native_sim_lib_path()}")
            return lib
        '''
    )

    native_batch_sim_block = textwrap.dedent(
        '''\
        class NativeBatchSim:
            """自包含 C++17 ABI v3 批量仿真句柄（支持公开态生成、CRN 克隆、8.9M/0.55M 融合滚演与终局精算）。"""

            def __init__(self, handle: int, lib: ctypes.CDLL, batch_size: int) -> None:
                self._handle = int(handle)
                self._lib = lib
                self._batch_size = int(batch_size)
                self._buf_active = np.empty(self._batch_size, dtype=np.int32)
                self._buf_done = np.empty(self._batch_size, dtype=np.uint8)
                self._buf_evals = (TerminalEvalC * self._batch_size)()

            @classmethod
            def spawn_from_public_state(
                cls,
                public_state_snapshot: Any,
                preset_spec: Any,
                rules_table: Any,
                objective_cfg: TieredObjectiveConfig | None,
                budget: ModifierBudget,
                num_particles: int,
                crn_seed: int,
                *,
                belief: Any = None,
                enforce_score_gate: bool = False,
                strict_live_events: bool = True,
                allow_buy_note: bool = True,
            ) -> "NativeBatchSim":
                if num_particles <= 0:
                    raise ValueError("num_particles must be >= 1")
                lib = _require_lib()

                snap, setup, _note_history = pack_public_snapshot(public_state_snapshot)
                if setup is None:
                    setup = preset_spec
                if setup is None:
                    raise ValueError("Either public_state_snapshot.setup or preset_spec must be provided")

                packed = _extract_setup_pools_and_concerto(setup, rules_table)
                obj_c = _pack_objective_config(objective_cfg, enforce_score_gate=enforce_score_gate)

                n_cand = 0
                cand_arr = None
                w_arr = None
                proc_arr = None
                if belief is not None:
                    cand_arr, w_arr, proc_arr = _pack_belief_candidates(belief)
                    n_cand = len(w_arr)

                p_D = packed["pool_D"]
                p_C = packed["pool_C"]
                p_N = packed["pool_N"]
                handle = lib.stella_sim_spawn_from_public(
                    ctypes.byref(snap),
                    len(p_D), p_D.ctypes.data_as(_C_INT32_P) if len(p_D) else None,
                    len(p_C), p_C.ctypes.data_as(_C_INT32_P) if len(p_C) else None,
                    len(p_N), p_N.ctypes.data_as(_C_INT32_P) if len(p_N) else None,
                    packed["g_count"],
                    packed["group_tier_offsets"].ctypes.data_as(_C_INT32_P),
                    packed["tier_req_offsets"].ctypes.data_as(_C_INT32_P),
                    packed["req_note_idx"].ctypes.data_as(_C_INT32_P),
                    packed["req_cnt"].ctypes.data_as(_C_INT32_P),
                    packed["tier_scores"].ctypes.data_as(_C_INT32_P),
                    ctypes.byref(obj_c),
                    int(budget.pot_budget),
                    int(budget.note_budget),
                    n_cand,
                    cand_arr.ctypes.data_as(_C_INT32_P) if n_cand > 0 else None,
                    w_arr.ctypes.data_as(_C_DOUBLE_P) if n_cand > 0 else None,
                    len(proc_arr) if proc_arr is not None else 0,
                    proc_arr.ctypes.data_as(_C_INT32_P) if (proc_arr is not None and len(proc_arr) > 0) else None,
                    int(num_particles),
                    ctypes.c_uint64(int(crn_seed) & 0xFFFFFFFFFFFFFFFF),
                )
                if not handle:
                    raise RuntimeError("stella_sim_spawn_from_public returned NULL")
                if not strict_live_events:
                    rc = lib.stella_sim_set_strict_live_events(ctypes.c_void_p(handle), 0)
                    if rc != 0:
                        lib.stella_sim_destroy(ctypes.c_void_p(handle))
                        raise RuntimeError(f"stella_sim_set_strict_live_events(0) failed (rc={rc})")
                if not allow_buy_note:
                    rc = lib.stella_sim_set_allow_buy_note(ctypes.c_void_p(handle), 0)
                    if rc != 0:
                        lib.stella_sim_destroy(ctypes.c_void_p(handle))
                        raise RuntimeError(f"stella_sim_set_allow_buy_note(0) failed (rc={rc})")
                return cls(handle, lib, int(num_particles))
        '''
    )

    inspect_actions_method = textwrap.indent(
        textwrap.dedent(
            '''\
            def inspect_env_actions(self, env_idx: int = 0) -> tuple[dict[str, Any], ...]:
                self._ensure_open()
                ins = EnvInspectC()
                rc = self._lib.stella_sim_inspect_env(
                    ctypes.c_void_p(self._handle), int(env_idx), ctypes.byref(ins)
                )
                if rc != 0:
                    raise IndexError(f"env_idx {env_idx} out of range [0, {self._batch_size})")
                actions = []
                for i in range(ins.act_count):
                    off = i * 5
                    actions.append(
                        {
                            "kind": JOINT_ID_TO_KIND[int(ins.actions[off + 0])],
                            "index": int(ins.actions[off + 1]),
                            "price": int(ins.actions[off + 2]),
                            "type": int(ins.actions[off + 3]),
                            "sid": int(ins.actions[off + 4]),
                        }
                    )
                return tuple(actions)
            '''
        ),
        "    ",
    )

    proj_fn = textwrap.dedent(
        '''\
        @lru_cache(maxsize=1)
        def _get_projector_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            proj = PublicProjector()
            route_tbl = np.ascontiguousarray(proj.route_table, dtype=np.float32).reshape(-1)
            ev_prob = np.ascontiguousarray(proj.event_probability, dtype=np.float32).reshape(-1)
            ev_delta = np.ascontiguousarray(proj.event_delta, dtype=np.float32).reshape(-1)
            return route_tbl, ev_prob, ev_delta
        '''
    )

    footer = textwrap.dedent(
        '''\
        __all__ = [
            "COND_ACTION_DIM",
            "COND_STATE_DIM",
            "DEFAULT_UNIVERSAL_OBJECTIVE",
            "EXPECTED_ABI_VERSION",
            "EnvInspectC",
            "NativeBatchSim",
            "NativeNNModel",
            "NativeTinyNNModel",
            "PublicSnapshotC",
            "TieredObjectiveConfig",
            "is_native_sim_available",
            "native_nn_cpu_caps",
            "native_sim_lib_path",
            "pack_public_snapshot",
            "reload_native_sim_lib",
        ]
        '''
    )

    return "\n\n".join(
        [
            header.rstrip(),
            consts_and_structs,
            sig_fn,
            loader_block.rstrip(),
            packing_helpers,
            pack_belief_fn,
            native_batch_sim_block.rstrip() + "\n\n" + nbs_class_body.rstrip() + "\n\n" + inspect_actions_method.rstrip(),
            unpack_and_nn_pack,
            proj_fn.rstrip(),
            nn_pack_and_classes,
            footer.rstrip(),
        ]
    ) + "\n"


def _render_online_search_py() -> str:
    return textwrap.dedent(
        '''\
        """自包含零泄漏 F19–F20 终局 Z-Gated 多步在线搜索引擎（支持 v4 Tiny-Net、零透视 2-Ply 与 F20 精确求解）。

        核心契约：
        1. 严格零泄漏：仅从 MaaStellaSora 公开可观测字段构建 `PublicStateSnapshot`，支持 G1/G2/G3/G4 对齐；
        2. 完整支持 6 档命名预设：`f18_20_hybrid_500ms`、`f19_20_hybrid_500ms`、`afk_f19_20_2000ms`、
           `v4_tiny_500ms`、`v4_tiny_2ply_500ms`、`v4_tiny_2ply_afk_2000ms`；
        3. 根节点始终使用完整 `8.9M` 策略，滚演优先分发 `0.55M` `NativeTinyNNModel`，并支持 F20 低币精确 Expectimax；
        4. 严格硬截止墙钟守卫（`allow_timeout_override=False`）与 fail-open 保护：缺失 DLL 或超时时零异常回退纯 NumPy 贪心策略。
        """
        from __future__ import annotations

        import ctypes
        from dataclasses import dataclass, field, replace
        import hashlib
        import json
        import math
        from pathlib import Path
        import struct
        import time
        from types import SimpleNamespace
        from typing import Any, Mapping, Sequence

        import numpy as np

        from ..critic.vendor import stella_sim as _sim
        from .f20_exact import solve_f20_exact
        from .features import (
            DEFAULT_NOTE_BASE_PRICE_PER_QTY,
            MELODY_TO_NOTE_ID,
            encode_joint_menu,
            extract_disc_ids,
            get_default_note_rules,
            make_joint_state_view,
            parse_note_counts,
        )
        from .modifiers import ModifierBudget, extract_concerto_tables
        from .native_sim import (
            DEFAULT_UNIVERSAL_OBJECTIVE,
            EnvInspectC,
            NativeBatchSim,
            NativeNNModel,
            NativeTinyNNModel,
            PublicSnapshotC,
            TieredObjectiveConfig,
            _C_INT32_P,
            _extract_setup_pools_and_concerto,
            _pack_objective_config,
            _require_lib,
            is_native_sim_available,
        )
        from .policy import NumpyConditionedJointPolicy
        from .tiny_rollout import BatchedTinyRolloutPolicy

        SEARCH_PRESETS: tuple[str, ...] = (
            "f18_20_hybrid_500ms",
            "f19_20_hybrid_500ms",
            "afk_f19_20_2000ms",
            "v4_tiny_500ms",
            "v4_tiny_2ply_500ms",
            "v4_tiny_2ply_afk_2000ms",
        )

        _ALLOWED_INNER_PHASE_IDS: frozenset[int] = frozenset((5, 6, 8))  # PAGE, ENHANCE_PAGE, SHOP


        @dataclass(frozen=True)
        class PublicStateSnapshot:
            """严格仅含实机公开可观测字段的状态快照。"""

            core: Any
            notes: tuple[int, ...]
            setup: Any
            original_pools: tuple[tuple[int, ...], ...]
            full_stock: tuple[Any, ...] = ()
            event_disabled: tuple[int, ...] = ()
            event_option_cnt: int | None = None
            note_history: tuple[Any, ...] = ()
            shelf_generation: int = 0
            shelf_cause: str = ""

            @property
            def goods(self) -> tuple[Any, ...]:
                return tuple(g for g in self.full_stock if not getattr(g, "purchased", False))

            def public_fingerprint_seed(self, base_seed: int = 0) -> int:
                c = self.core
                payload = {
                    "base": int(base_seed),
                    "phase": str(c.phase),
                    "node": int(c.node),
                    "floor": int(c.floor),
                    "coins": int(c.coins),
                    "shop": int(c.shopOrdinal),
                    "restocks": int(c.restocks),
                    "paid": int(c.paidIndex),
                    "free": bool(c.freeEnhance),
                    "event": int(c.eventId),
                    "ev_opts": [int(x) for x in c.eventOptions],
                    "ev_dis": [int(x) for x in self.event_disabled],
                    "offer": [[int(v) for v in row] for row in c.offer],
                    "H": [[int(v) for v in row] for row in c.H],
                    "notes": [int(x) for x in self.notes],
                    "goods": [
                        (
                            int(g.sid),
                            str(g.type),
                            int(g.note_id),
                            int(g.quantity),
                            int(g.price),
                            bool(getattr(g, "purchased", False)),
                        )
                        for g in self.full_stock
                    ],
                }
                raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
                return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")

            @classmethod
            def from_maa_state(
                cls,
                core_state: Any,
                *,
                original_pools: Sequence[Sequence[int]] | None = None,
                note_context: Mapping[str, Any] | None = None,
                visible_items: Sequence[Mapping[str, Any]] | None = None,
                event_disabled: Sequence[int] = (),
                lead_element: int | None = None,
                rules: Any = None,
            ) -> "PublicStateSnapshot":
                core = core_state
                c_src = getattr(core, "source", None)
                keep_shop_shelf = bool(
                    str(core.phase) == "SHOP"
                    or (
                        str(core.phase) in ("PAGE", "ENHANCE_PAGE")
                        and c_src is not None
                        and str(getattr(c_src, "returnPhase", "")) == "SHOP"
                    )
                )
                if (int(core.shopOrdinal) >= 4 or int(core.node) > len(_sim.ROUTE)) and keep_shop_shelf:
                    if core.shopReturnPhase != "END":
                        core = replace(core, shopReturnPhase="END")

                if original_pools is not None:
                    orig_pools = tuple(tuple(int(v) for v in row) for row in original_pools)
                else:
                    buckets = [list(p) for p in core.pools]
                    for role, quality, target, _level, count in core.H:
                        pi = 2 * (int(role) - 1) + int(quality) - 1
                        buckets[pi].extend([int(target)] * int(count))
                    orig_pools = tuple(tuple(int(v) for v in b) for b in buckets)

                nc = note_context if isinstance(note_context, Mapping) else {}
                notes_arr = parse_note_counts(nc)
                raw_discs = extract_disc_ids(nc.get("main_discs"))
                use_rules = rules if rules is not None else get_default_note_rules()
                known_discs = getattr(use_rules, "discs", None)
                disc_ids = tuple(d for d in raw_discs if d in known_discs) if known_discs is not None else raw_discs

                tower_raw = str(nc.get("tower") or "light_earth")
                tower_alias = {"光土": "light_earth", "水风": "water_wind", "火暗": "fire_dark"}
                tower = tower_alias.get(tower_raw, tower_raw)

                eff_lead = lead_element if lead_element is not None else nc.get("lead_element")
                if eff_lead is not None:
                    el_i = int(eff_lead)
                    eet_to_nid = {1: 90018, 2: 90019, 3: 90021, 4: 90020, 5: 90022, 6: 90023}
                    eff_lead = eet_to_nid.get(el_i, el_i)

                setup = SimpleNamespace(
                    tower=tower,
                    main_disc_ids=disc_ids,
                    main_discs=disc_ids,
                    auxiliary_discs=(),
                    lead_element=int(eff_lead) if eff_lead is not None else None,
                )

                items = visible_items if visible_items is not None else nc.get("visible_items")
                full_stock: list[Any] = []
                if keep_shop_shelf and items:
                    drink_price_idx = {100: 0, 160: 1, 200: 2}
                    drink_counts = [[0, 0, 0], [0, 0, 0]]
                    sid = 0
                    for item in items:
                        if bool(item.get("bought", False)):
                            continue
                        iname = str(item.get("internal_name", ""))
                        price = int(item.get("price", 0))
                        qty = int(item.get("quantity", 5 if iname in MELODY_TO_NOTE_ID else 1))
                        nid = MELODY_TO_NOTE_ID.get(iname)
                        if nid is not None:
                            if price <= 0:
                                continue
                            base_p = max(
                                price,
                                DEFAULT_NOTE_BASE_PRICE_PER_QTY.get(qty, max(price, int(qty * 18))),
                            )
                            full_stock.append(
                                SimpleNamespace(
                                    sid=sid,
                                    type="note",
                                    note_id=nid,
                                    quantity=qty,
                                    base_price=base_p,
                                    price=price,
                                    role=0,
                                    generation=1,
                                    cause="INITIAL",
                                    purchased=False,
                                )
                            )
                            sid += 1
                        elif price in drink_price_idx:
                            spec = bool(item.get("trekker_specified", False))
                            role = 2 if spec else 1
                            drink_counts[1 if spec else 0][drink_price_idx[price]] += 1
                            full_stock.append(
                                SimpleNamespace(
                                    sid=sid,
                                    type="drink",
                                    note_id=0,
                                    quantity=1,
                                    base_price=max(200, price),
                                    price=price,
                                    role=role,
                                    generation=1,
                                    cause="INITIAL",
                                    purchased=False,
                                )
                            )
                            sid += 1
                    reconstructed_stock = (tuple(drink_counts[0]), tuple(drink_counts[1]))
                    if core.stock != reconstructed_stock:
                        core = replace(core, stock=reconstructed_stock)

                return cls(
                    core=core,
                    notes=tuple(notes_arr),
                    setup=setup,
                    original_pools=orig_pools,
                    full_stock=tuple(full_stock),
                    event_disabled=tuple(int(x) for x in event_disabled),
                    event_option_cnt=None,
                    note_history=(),
                )


        @dataclass(frozen=True)
        class SearchTriggerConfig:
            enabled_phases: tuple[str, ...] = ("PAGE", "ENHANCE_PAGE", "SHOP")
            min_floor: int = 19
            max_floor: int = 20
            min_actions: int = 2
            max_q_gap: float | None = 0.40
            max_q_gap_by_phase: Mapping[str, float] | None = None
            force_include_lv0_must6: bool = True
            trigger_on_fatal_slot: bool = True


        @dataclass(frozen=True)
        class ZGateConfig:
            stage1_z_g: float = 1.0
            stage1_min_dg: float = 0.06
            stage1_z_r: float = 1.5
            stage1_min_dr: float = 2.0
            z_g_thresh: float = 1.65
            min_dg: float = 0.06
            z_r_thresh: float = 2.0
            min_dr: float = 2.5
            min_dg_for_r_override: float = -1e-6
            se_g_floor: float = 0.04
            se_r_floor: float = 1.0
            require_stage2_nonneg: bool = True


        @dataclass(frozen=True)
        class OnlineSearchConfig:
            top_k: int = 2
            max_candidate_q_gap: float | None = 0.5
            rollout_particles: int = 16
            two_stage: bool = True
            confirm_particles: int = 16
            floor_schedule: tuple[tuple[int, int, int, int, int], ...] | None = (
                (19, 19, 2, 16, 16),
                (20, 20, 3, 16, 32),
            )
            max_rollout_steps: int | None = None
            budget_ms: float = 500.0
            safety_margin_ms: float = 30.0
            allow_timeout_override: bool = False
            num_threads: int = 4
            precision: str = "fp32"
            base_seed: int = 20261208
            force_include_lv0_must6: bool = True
            use_f20_exact: bool = False
            two_ply_enabled: bool = False
            two_ply_min_floor: int = 19
            two_ply_m_outer: int = 24
            two_ply_k2: int = 2
            two_ply_m_inner: int = 12
            two_ply_inner_q_gap: float = 0.22
            strict_live_events: bool = True
            allow_buy_note: bool = True
            tiny_rollout_npz: str | None = None
            trigger: SearchTriggerConfig = field(default_factory=SearchTriggerConfig)
            zgate: ZGateConfig = field(default_factory=ZGateConfig)


        @dataclass(frozen=True)
        class ChallengerStats:
            action_index: int
            mean_g: float
            mean_r: float
            mean_dg: float
            mean_dr: float
            se_g: float
            se_r: float
            z_g: float
            z_r: float
            passes_screen: bool
            passes_override: bool


        @dataclass(frozen=True)
        class SearchDecision:
            action_index: int
            base_action_index: int
            override_applied: bool
            search_triggered: bool
            trigger_reason: str
            q_values: np.ndarray
            v_state: float
            state_probs: np.ndarray
            action_probs: np.ndarray
            candidate_indices: tuple[int, ...]
            stage1_particles: int
            stage2_particles: int
            rollout_steps: int
            nn_forwards: int
            deadline_hit: bool
            elapsed_ms: float
            challenger_stats: tuple[ChallengerStats, ...] = ()
            chosen_z: float = 0.0
            actual_backend: str = ""
            fallback_reason: str = ""
            concerto_status: str = "known"


        def make_search_preset(
            name: str = "f19_20_hybrid_500ms",
            *,
            budget_ms: float | None = None,
            safety_margin_ms: float | None = None,
            num_threads: int = 4,
            precision: str = "fp32",
            min_floor: int | None = None,
            allow_timeout_override: bool = False,
            use_f20_exact: bool | None = None,
            allow_buy_note: bool = True,
            tiny_rollout_npz: str | None = None,
            base_seed: int = 20261208,
        ) -> OnlineSearchConfig:
            key = str(name).strip().lower()
            if key not in SEARCH_PRESETS:
                raise ValueError(f"Unknown search preset={name!r}; expected one of {SEARCH_PRESETS}")

            eff_f20_exact = key.startswith("v4_tiny") if use_f20_exact is None else bool(use_f20_exact)
            zgate = ZGateConfig()

            if key == "v4_tiny_500ms":
                eff_min_floor = 19 if min_floor is None else int(min_floor)
                return OnlineSearchConfig(
                    top_k=3,
                    max_candidate_q_gap=0.8,
                    rollout_particles=32,
                    two_stage=True,
                    confirm_particles=64,
                    floor_schedule=((19, 19, 3, 32, 64), (20, 20, 3, 32, 96)),
                    max_rollout_steps=None,
                    budget_ms=500.0 if budget_ms is None else float(budget_ms),
                    safety_margin_ms=25.0 if safety_margin_ms is None else float(safety_margin_ms),
                    allow_timeout_override=bool(allow_timeout_override),
                    num_threads=max(1, int(num_threads)),
                    precision=str(precision),
                    base_seed=int(base_seed),
                    force_include_lv0_must6=True,
                    use_f20_exact=eff_f20_exact,
                    allow_buy_note=bool(allow_buy_note),
                    two_ply_enabled=False,
                    tiny_rollout_npz=tiny_rollout_npz,
                    trigger=SearchTriggerConfig(
                        enabled_phases=("PAGE", "ENHANCE_PAGE", "SHOP"),
                        min_floor=eff_min_floor,
                        max_floor=20,
                        max_q_gap=0.42,
                        max_q_gap_by_phase={"PAGE": 0.42, "SHOP": 0.20, "ENHANCE_PAGE": 0.80},
                        force_include_lv0_must6=True,
                        trigger_on_fatal_slot=True,
                    ),
                    zgate=zgate,
                )

            if key in ("v4_tiny_2ply_500ms", "v4_tiny_2ply_afk_2000ms"):
                is_afk = key == "v4_tiny_2ply_afk_2000ms"
                m_out = 32 if is_afk else 24
                m_in = 16 if is_afk else 12
                eff_min_floor = 19 if min_floor is None else int(min_floor)
                two_ply_zgate = ZGateConfig(
                    stage1_z_g=1.0,
                    stage1_min_dg=0.05,
                    stage1_z_r=1.5,
                    stage1_min_dr=2.0,
                    z_g_thresh=1.55,
                    min_dg=0.055,
                    z_r_thresh=2.0,
                    min_dr=2.5,
                    min_dg_for_r_override=-1e-6,
                    se_g_floor=0.035,
                    se_r_floor=1.0,
                    require_stage2_nonneg=False,
                )
                return OnlineSearchConfig(
                    top_k=3,
                    max_candidate_q_gap=0.80,
                    rollout_particles=m_out,
                    two_stage=False,
                    confirm_particles=0,
                    floor_schedule=None,
                    max_rollout_steps=None,
                    budget_ms=(2000.0 if is_afk else 500.0) if budget_ms is None else float(budget_ms),
                    safety_margin_ms=(40.0 if is_afk else 25.0) if safety_margin_ms is None else float(safety_margin_ms),
                    allow_timeout_override=bool(allow_timeout_override),
                    num_threads=max(1, int(num_threads)),
                    precision=str(precision),
                    base_seed=int(base_seed),
                    force_include_lv0_must6=True,
                    use_f20_exact=eff_f20_exact,
                    allow_buy_note=bool(allow_buy_note),
                    two_ply_enabled=True,
                    two_ply_min_floor=eff_min_floor,
                    two_ply_m_outer=m_out,
                    two_ply_k2=2,
                    two_ply_m_inner=m_in,
                    two_ply_inner_q_gap=0.22,
                    tiny_rollout_npz=tiny_rollout_npz,
                    trigger=SearchTriggerConfig(
                        enabled_phases=("PAGE", "ENHANCE_PAGE", "SHOP"),
                        min_floor=eff_min_floor,
                        max_floor=20,
                        max_q_gap=0.40 if is_afk else 0.35,
                        max_q_gap_by_phase=(
                            {"PAGE": 0.40, "SHOP": 0.20, "ENHANCE_PAGE": 0.80}
                            if is_afk
                            else {"PAGE": 0.35, "SHOP": 0.18, "ENHANCE_PAGE": 0.70}
                        ),
                        force_include_lv0_must6=True,
                        trigger_on_fatal_slot=True,
                    ),
                    zgate=two_ply_zgate,
                )

            if key == "afk_f19_20_2000ms":
                eff_min_floor = 19 if min_floor is None else int(min_floor)
                return OnlineSearchConfig(
                    top_k=3,
                    max_candidate_q_gap=1.0,
                    rollout_particles=32,
                    two_stage=True,
                    confirm_particles=32,
                    floor_schedule=((19, 19, 3, 32, 32), (20, 20, 3, 32, 64)),
                    max_rollout_steps=None,
                    budget_ms=2000.0 if budget_ms is None else float(budget_ms),
                    safety_margin_ms=40.0 if safety_margin_ms is None else float(safety_margin_ms),
                    allow_timeout_override=bool(allow_timeout_override),
                    num_threads=max(1, int(num_threads)),
                    precision=str(precision),
                    base_seed=int(base_seed),
                    force_include_lv0_must6=True,
                    use_f20_exact=eff_f20_exact,
                    allow_buy_note=bool(allow_buy_note),
                    tiny_rollout_npz=tiny_rollout_npz,
                    trigger=SearchTriggerConfig(
                        enabled_phases=("PAGE", "ENHANCE_PAGE", "SHOP"),
                        min_floor=eff_min_floor,
                        max_floor=20,
                        max_q_gap=0.45,
                        max_q_gap_by_phase={"PAGE": 0.45, "SHOP": 0.22, "ENHANCE_PAGE": 0.85},
                        force_include_lv0_must6=True,
                        trigger_on_fatal_slot=True,
                    ),
                    zgate=zgate,
                )

            surgical_q_gaps = {"PAGE": 0.40, "SHOP": 0.18, "EVENT": 0.35, "ENHANCE_PAGE": 0.80}
            if key == "f18_20_hybrid_500ms":
                default_min_f = 18
                schedule = ((18, 19, 2, 16, 16), (20, 20, 3, 16, 32))
            else:
                default_min_f = 19
                schedule = ((19, 19, 2, 16, 16), (20, 20, 3, 16, 32))
            eff_min_floor = int(min_floor) if min_floor is not None else default_min_f
            return OnlineSearchConfig(
                top_k=2,
                max_candidate_q_gap=0.5,
                rollout_particles=16,
                two_stage=True,
                confirm_particles=16,
                floor_schedule=schedule,
                max_rollout_steps=None,
                budget_ms=500.0 if budget_ms is None else float(budget_ms),
                safety_margin_ms=30.0 if safety_margin_ms is None else float(safety_margin_ms),
                allow_timeout_override=bool(allow_timeout_override),
                num_threads=max(1, int(num_threads)),
                precision=str(precision),
                base_seed=int(base_seed),
                force_include_lv0_must6=True,
                use_f20_exact=eff_f20_exact,
                allow_buy_note=bool(allow_buy_note),
                tiny_rollout_npz=tiny_rollout_npz,
                trigger=SearchTriggerConfig(
                    enabled_phases=("PAGE", "ENHANCE_PAGE", "SHOP"),
                    min_floor=eff_min_floor,
                    max_floor=20,
                    max_q_gap=0.40,
                    max_q_gap_by_phase=surgical_q_gaps,
                    force_include_lv0_must6=True,
                    trigger_on_fatal_slot=True,
                ),
                zgate=zgate,
            )


        def evaluate_paired_candidates(
            g_mat: np.ndarray,
            r_mat: np.ndarray,
            candidate_indices: Sequence[int],
            cfg: ZGateConfig,
        ) -> tuple[bool, int, float, tuple[ChallengerStats, ...]]:
            k, m = g_mat.shape
            if k <= 1 or m <= 1:
                return False, 0, 0.0, ()

            sqrt_m = math.sqrt(float(m))
            stats: list[ChallengerStats] = []
            best_k = 0
            best_key = (0.0, 0.0)
            best_z = 0.0

            for ci in range(1, k):
                dg = g_mat[ci] - g_mat[0]
                dr = r_mat[ci] - r_mat[0]
                mean_dg = float(dg.mean())
                mean_dr = float(dr.mean())
                se_g = float(dg.std(ddof=1) / sqrt_m)
                se_r = float(dr.std(ddof=1) / sqrt_m)
                z_g = mean_dg / max(se_g, cfg.se_g_floor)
                z_r = mean_dr / max(se_r, cfg.se_r_floor)

                pass_screen = bool(
                    (z_g >= cfg.stage1_z_g)
                    or (mean_dg >= cfg.stage1_min_dg)
                    or (mean_dg >= cfg.min_dg_for_r_override and z_r >= cfg.stage1_z_r and mean_dr >= cfg.stage1_min_dr)
                )
                pass_g = bool(z_g >= cfg.z_g_thresh and mean_dg >= cfg.min_dg)
                pass_r = bool(mean_dg >= cfg.min_dg_for_r_override and z_r >= cfg.z_r_thresh and mean_dr >= cfg.min_dr)
                pass_ovr = pass_g or pass_r

                stats.append(
                    ChallengerStats(
                        action_index=int(candidate_indices[ci]),
                        mean_g=float(g_mat[ci].mean()),
                        mean_r=float(r_mat[ci].mean()),
                        mean_dg=mean_dg,
                        mean_dr=mean_dr,
                        se_g=se_g,
                        se_r=se_r,
                        z_g=z_g,
                        z_r=z_r,
                        passes_screen=pass_screen,
                        passes_override=pass_ovr,
                    )
                )
                if pass_ovr:
                    z_eff = max(z_g if pass_g else 0.0, 0.75 * z_r if pass_r else 0.0)
                    cand_key = (mean_dg, mean_dr)
                    if cand_key > best_key:
                        best_key = cand_key
                        best_k = ci
                        best_z = float(z_eff)

            return (best_k != 0), best_k, best_z, tuple(stats)


        def _find_lv0_must6_action_indices(snapshot: PublicStateSnapshot, actions: Sequence[Any]) -> tuple[int, ...]:
            core = snapshot.core
            if str(getattr(core, "phase", "")) != "PAGE":
                return ()
            offer = getattr(core, "offer", ()) or ()
            if not offer:
                return ()
            indices: list[int] = []
            for idx, act in enumerate(actions):
                if str(getattr(act, "kind", "")) != "SELECT":
                    continue
                slot = int(getattr(act, "index", 0))
                if not (1 <= slot <= len(offer)):
                    continue
                card = offer[slot - 1]
                if len(card) >= 6 and int(card[0]) == 1 and int(card[4]) == 0 and int(card[3]) == 6:
                    indices.append(idx)
            return tuple(indices)


        def _distinct_order_from_inspect(ins: Any, q: np.ndarray) -> list[int]:
            n_act = int(ins.act_count)
            if n_act <= 0:
                return []
            qty_by_sid: dict[int, int] = {}
            for gi in range(int(ins.pub.goods_count)):
                off = gi * 10
                if ins.pub.goods_rows[off + 9] == 0:
                    qty_by_sid[int(ins.pub.goods_rows[off + 0])] = int(ins.pub.goods_rows[off + 3])

            def _key(i: int) -> tuple:
                off = i * 5
                k = int(ins.actions[off + 0])
                idx = int(ins.actions[off + 1])
                price = int(ins.actions[off + 2])
                atype = int(ins.actions[off + 3])
                if k == 2:
                    return (2, price, atype)
                if k == 3:
                    sid = int(ins.actions[off + 4])
                    return (3, atype, price, qty_by_sid.get(sid, 0))
                return (k, idx, price, atype)

            base_idx = int(np.argmax(q[:n_act]))
            order = sorted(range(n_act), key=lambda i: (-float(q[i]), i))
            out = [base_idx]
            seen = {_key(base_idx)}
            for idx in order:
                if idx == base_idx:
                    continue
                ek = _key(idx)
                if ek in seen:
                    continue
                seen.add(ek)
                out.append(int(idx))
            return out


        def _find_lv0_must6_from_inspect(ins: Any, original_pools: Sequence[Sequence[int]] = ()) -> tuple[int, ...]:
            if int(ins.pub.phase) != 5:
                return ()
            n_act = int(ins.act_count)
            n_off = int(ins.pub.offer_count)
            if n_act <= 0 or n_off <= 0:
                return ()
            out: list[int] = []
            for ai in range(n_act):
                a_off = ai * 5
                if int(ins.actions[a_off + 0]) != 0:
                    continue
                slot = int(ins.actions[a_off + 1]) - 1
                if not (0 <= slot < n_off):
                    continue
                o_off = slot * 7
                role = int(ins.pub.offer_rows[o_off + 1])
                quality = int(ins.pub.offer_rows[o_off + 2])
                target = int(ins.pub.offer_rows[o_off + 3])
                old_lv = int(ins.pub.offer_rows[o_off + 4])
                if old_lv != 0 or target != 6:
                    continue
                if original_pools:
                    p_slot = 2 * (role - 1) + (quality - 1)
                    if 0 <= p_slot < len(original_pools) and 6 not in original_pools[p_slot]:
                        continue
                out.append(int(ai))
            return tuple(out)


        def _independent_inner_seed(root_crn_seed: int, env_idx: int, pub_snap: Any) -> int:
            raw = struct.pack(
                "<QQiiiiiii",
                int(root_crn_seed) & 0xFFFFFFFFFFFFFFFF,
                0x5A172B17C3D4E5F6,
                int(env_idx),
                int(pub_snap.node),
                int(pub_snap.floor),
                int(pub_snap.phase),
                int(pub_snap.coins),
                int(pub_snap.steps),
                int(pub_snap.restocks),
            )
            return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")


        def _resolve_native_root_actions(handle: NativeBatchSim, caller_actions: Sequence[Any]) -> np.ndarray:
            if handle.batch_size <= 0 or not caller_actions:
                return np.full(len(caller_actions), -1, dtype=np.int64)
            native_acts = handle.inspect_env_actions(0)
            out = np.full(len(caller_actions), -1, dtype=np.int64)
            for ci, act in enumerate(caller_actions):
                a_kind = str(act.kind)
                a_index = int(getattr(act, "index", 0))
                a_price = int(getattr(act, "price", 0))
                a_type = int(getattr(act, "type", 0))
                a_key = str(getattr(act, "key", "") or "")

                found = -1
                if a_kind == "BUY" and a_key.startswith("04_DRINK_SID_"):
                    target_sid = int(a_key.rsplit("_", 1)[-1])
                    for i, na in enumerate(native_acts):
                        if na["kind"] == "BUY" and na["sid"] == target_sid and na["type"] == a_type and na["price"] == a_price:
                            found = i
                            break
                if found < 0 and a_kind == "BUY_NOTE":
                    target_sid = a_index - 1
                    for i, na in enumerate(native_acts):
                        if na["kind"] == "BUY_NOTE" and na["sid"] == target_sid and na["type"] == a_type and na["price"] == a_price:
                            found = i
                            break
                    if found < 0:
                        for i, na in enumerate(native_acts):
                            if na["kind"] == "BUY_NOTE" and na["type"] == a_type and na["price"] == a_price:
                                found = i
                                break
                if found < 0:
                    for i, na in enumerate(native_acts):
                        if na["kind"] == a_kind and na["index"] == a_index and na["price"] == a_price and na["type"] == a_type:
                            found = i
                            break
                if found < 0 and a_kind == "BUY":
                    for i, na in enumerate(native_acts):
                        if na["kind"] == "BUY" and na["type"] == a_type and na["price"] == a_price:
                            found = i
                            break
                if found < 0 and a_kind in ("REROLL", "ENHANCE", "RESTOCK", "LEAVE", "SKIP_EVENT"):
                    for i, na in enumerate(native_acts):
                        if na["kind"] == a_kind:
                            found = i
                            break
                if found < 0 and a_kind in ("SELECT", "EVENT_OPTION"):
                    for i, na in enumerate(native_acts):
                        if na["kind"] == a_kind and na["index"] == a_index:
                            found = i
                            break
                out[ci] = found
            return out


        class MaaNativeSearcher:
            """驻留于 ValueModel 的自包含零重载实机原生在线搜索引擎（支持 v4 Tiny-Net / 2-Ply / F20 精确解 / fail-open）。"""

            def __init__(
                self,
                policy: NumpyConditionedJointPolicy,
                config: OnlineSearchConfig,
                *,
                rollout_tiny_policy: BatchedTinyRolloutPolicy | None = None,
                tiny_rollout_npz: str | Path | None = None,
            ) -> None:
                self.policy = policy
                self.config = config
                self._nn_model: NativeNNModel | None = None
                self._nn_init_failed: bool = False
                self._nn_init_error: str = ""
                self._tiny_policy: BatchedTinyRolloutPolicy | None = rollout_tiny_policy
                self._tiny_nn_model: NativeTinyNNModel | None = None
                self._tiny_nn_init_failed: bool = False
                self._tiny_nn_init_error: str = ""

                eff_tiny_path = tiny_rollout_npz or config.tiny_rollout_npz
                if self._tiny_policy is None and eff_tiny_path is not None:
                    tp = Path(eff_tiny_path)
                    if tp.is_file():
                        try:
                            self._tiny_policy = BatchedTinyRolloutPolicy.load(tp, pretranspose=True)
                        except Exception as exc:
                            self._tiny_policy = None
                            self._tiny_nn_init_error = f"tiny_load_failed:{type(exc).__name__}:{exc}"
                    else:
                        self._tiny_nn_init_error = f"tiny_missing:{tp.name}"

            @property
            def has_tiny_rollout(self) -> bool:
                return self._tiny_policy is not None

            @property
            def tiny_load_error(self) -> str:
                return self._tiny_nn_init_error

            @property
            def is_ready(self) -> bool:
                return bool(is_native_sim_available() and self._ensure_nn_model() is not None)

            @property
            def tiny_rollout_active(self) -> bool:
                return self._ensure_tiny_nn_model() is not None

            def _ensure_nn_model(self) -> NativeNNModel | None:
                if not is_native_sim_available():
                    return None
                if self._nn_model is not None:
                    return self._nn_model
                if self._nn_init_failed:
                    return None
                try:
                    self._nn_model = NativeNNModel.from_params(
                        self.policy.params,
                        self.policy.metadata,
                        precision=self.config.precision,
                        num_threads=self.config.num_threads,
                    )
                    return self._nn_model
                except Exception as exc:
                    self._nn_init_failed = True
                    self._nn_init_error = f"nn_init_failed:{type(exc).__name__}:{exc}"
                    return None

            def _ensure_tiny_nn_model(self) -> NativeTinyNNModel | None:
                if not is_native_sim_available():
                    return None
                if self._tiny_nn_model is not None:
                    return self._tiny_nn_model
                if self._tiny_policy is None or self._tiny_nn_init_failed:
                    return None
                try:
                    self._tiny_nn_model = NativeTinyNNModel.from_params(
                        self._tiny_policy.params,
                        self._tiny_policy.metadata,
                        precision=self.config.precision,
                        num_threads=self.config.num_threads,
                    )
                    return self._tiny_nn_model
                except Exception as exc:
                    self._tiny_nn_init_failed = True
                    self._tiny_nn_init_error = f"tiny_nn_init_failed:{type(exc).__name__}:{exc}"
                    return None

            def _ensure_rollout_model(self) -> NativeTinyNNModel | NativeNNModel | None:
                tiny = self._ensure_tiny_nn_model()
                if tiny is not None:
                    return tiny
                return self._ensure_nn_model()

            def close(self) -> None:
                if self._tiny_nn_model is not None:
                    try:
                        self._tiny_nn_model.close()
                    except Exception:
                        pass
                    self._tiny_nn_model = None
                if self._nn_model is not None:
                    try:
                        self._nn_model.close()
                    except Exception:
                        pass
                    self._nn_model = None

            def __del__(self) -> None:
                self.close()

            def _resolve_floor_budget(self, floor: int) -> tuple[int, int, int]:
                if self.config.floor_schedule:
                    fl = int(floor)
                    for f_lo, f_hi, k, m1, m2 in self.config.floor_schedule:
                        if int(f_lo) <= fl <= int(f_hi):
                            return int(k), int(m1), int(m2)
                return (
                    int(self.config.top_k),
                    int(self.config.rollout_particles),
                    int(self.config.confirm_particles),
                )

            def _force_include_lv0_must6_enabled(self) -> bool:
                return bool(self.config.force_include_lv0_must6 and self.config.trigger.force_include_lv0_must6)

            @staticmethod
            def _distinct_ordered_indices(
                snapshot: PublicStateSnapshot,
                actions: Sequence[Any],
                q: np.ndarray,
                base_idx: int,
            ) -> list[int]:
                goods_by_sid = {int(g.sid): g for g in snapshot.goods}

                def _equiv_key(a: Any) -> tuple:
                    k = str(a.kind)
                    if k == "BUY":
                        return ("BUY", int(a.price), int(a.type))
                    if k == "BUY_NOTE":
                        g = goods_by_sid.get(int(a.index) - 1)
                        qty = int(g.quantity) if g is not None else 0
                        return ("BUY_NOTE", int(a.type), int(a.price), qty)
                    return (k, int(a.index), int(a.price), int(a.type))

                order = sorted(range(len(q)), key=lambda i: (-float(q[i]), i))
                out = [base_idx]
                seen = {_equiv_key(actions[base_idx])}
                for idx in order:
                    if idx == base_idx:
                        continue
                    ek = _equiv_key(actions[idx])
                    if ek in seen:
                        continue
                    seen.add(ek)
                    out.append(int(idx))
                return out

            def _check_trigger(
                self,
                snapshot: PublicStateSnapshot,
                actions: Sequence[Any],
                feat: Mapping[str, np.ndarray],
                q: np.ndarray,
                distinct_order: Sequence[int],
                lv0_must6_indices: Sequence[int],
            ) -> tuple[bool, str]:
                trig = self.config.trigger
                if len(distinct_order) < max(2, int(trig.min_actions)):
                    return False, "few_distinct_actions"
                core = snapshot.core
                phase = str(core.phase)
                floor = int(core.floor)
                if phase not in trig.enabled_phases:
                    return False, f"phase_filtered:{phase}"
                if not (int(trig.min_floor) <= floor <= int(trig.max_floor)):
                    return False, f"floor_filtered:{floor}"
                if self._force_include_lv0_must6_enabled() and lv0_must6_indices:
                    return True, "lv0_must6_offer"

                ca = feat["cond_actions"]
                if trig.trigger_on_fatal_slot and ca.shape[1] > 77 and bool((ca[:, 77] > 0.5).any()):
                    return True, "fatal_slot_877"

                gap_thr = (
                    trig.max_q_gap_by_phase.get(phase, trig.max_q_gap)
                    if trig.max_q_gap_by_phase is not None
                    else trig.max_q_gap
                )
                if gap_thr is not None:
                    q_gap = float(q[distinct_order[0]] - q[distinct_order[1]])
                    if q_gap <= float(gap_thr):
                        return True, f"q_gap:{q_gap:.3f}"
                    return False, f"q_gap_wide:{q_gap:.3f}"
                return True, "always"

            def _select_candidates(
                self,
                q: np.ndarray,
                distinct_order: Sequence[int],
                top_k: int,
                forced_indices: Sequence[int] = (),
            ) -> tuple[int, ...]:
                k = max(2, min(int(top_k), len(distinct_order)))
                base_idx = int(distinct_order[0])
                cands = [base_idx]
                max_gap = self.config.max_candidate_q_gap
                base_q = float(q[base_idx])
                for idx in distinct_order[1:]:
                    if max_gap is not None and (base_q - float(q[idx])) > float(max_gap):
                        continue
                    cands.append(int(idx))
                    if len(cands) >= k:
                        break
                if forced_indices:
                    cand_set = set(cands)
                    forced_set = {int(i) for i in forced_indices}
                    for idx in distinct_order:
                        i_int = int(idx)
                        if i_int in forced_set and i_int not in cand_set:
                            cands.append(i_int)
                            cand_set.add(i_int)
                return tuple(cands)

            def _rollout_handle_to_end(
                self,
                handle: NativeBatchSim,
                roll_model: NativeTinyNNModel | NativeNNModel,
                deadline: float,
                max_steps: int = 0,
            ) -> tuple[dict[str, np.ndarray] | None, int, int, bool]:
                rem_ms = (deadline - time.perf_counter()) * 1000.0
                if rem_ms <= 0.0:
                    return None, 0, 0, True
                if getattr(roll_model, "is_tiny_rollout", False):
                    fused = handle.rollout_to_end_tiny_fused(
                        roll_model,
                        max_steps=int(max_steps),
                        deadline_ms=rem_ms,
                        num_threads=self.config.num_threads,
                        return_leaf_val=False,
                    )
                else:
                    fused = handle.rollout_to_end_fused(
                        roll_model,
                        max_steps=int(max_steps),
                        deadline_ms=rem_ms,
                        num_threads=self.config.num_threads,
                        return_leaf_val=False,
                    )
                done_mask = np.asarray(fused["done_mask"], dtype=np.bool_)
                steps = int(fused["steps_run"])
                fwd = int(fused["nn_forwards"])
                timed_out = bool(fused["timed_out"]) or (not bool(np.all(done_mask)))
                if timed_out:
                    return None, steps, fwd, True
                return fused["terminal_eval"], steps, fwd, False

            def _rollout_candidates(
                self,
                roll_model: NativeTinyNNModel | NativeNNModel,
                snapshot: PublicStateSnapshot,
                actions: Sequence[Any],
                rules: Any,
                budget: ModifierBudget,
                objective_cfg: TieredObjectiveConfig,
                candidate_indices: Sequence[int],
                num_particles: int,
                crn_seed: int,
                deadline: float,
                allow_buy_note: bool = True,
            ) -> tuple[np.ndarray | None, np.ndarray | None, tuple[int, ...], int, int, bool]:
                if len(candidate_indices) <= 1 or int(num_particles) <= 0:
                    return None, None, tuple(candidate_indices), 0, 0, False
                if time.perf_counter() >= deadline:
                    return None, None, tuple(candidate_indices), 0, 0, True

                m = int(num_particles)
                src_handle = NativeBatchSim.spawn_from_public_state(
                    public_state_snapshot=snapshot,
                    preset_spec=snapshot.setup,
                    rules_table=rules,
                    objective_cfg=objective_cfg,
                    budget=budget,
                    num_particles=m,
                    crn_seed=crn_seed,
                    strict_live_events=self.config.strict_live_events,
                    allow_buy_note=bool(allow_buy_note),
                )
                roll_handle = None
                steps_done = 0
                nn_forwards = 0
                try:
                    caller_cands = [actions[idx] for idx in candidate_indices]
                    sim_idx_arr = _resolve_native_root_actions(src_handle, caller_cands)
                    if sim_idx_arr.size < 2 or int(sim_idx_arr[0]) < 0:
                        return None, None, tuple(candidate_indices), 0, 0, False
                    valid_pairs = [
                        (int(c_idx), int(s_idx))
                        for c_idx, s_idx in zip(candidate_indices, sim_idx_arr)
                        if int(s_idx) >= 0
                    ]
                    if len(valid_pairs) < 2:
                        return None, None, tuple(candidate_indices), 0, 0, False

                    matched_cands = tuple(c for c, _ in valid_pairs)
                    sim_cands = np.asarray([s for _, s in valid_pairs], dtype=np.int32)
                    k = len(matched_cands)

                    roll_handle = src_handle.clone_batch(k)
                    src_handle.close()
                    src_handle = None

                    init_acts = np.repeat(sim_cands, m)
                    done_mask = roll_handle.batch_step(init_acts)
                    steps_done = 1

                    if bool(np.all(done_mask)):
                        te = roll_handle.batch_terminal_eval()
                        return (
                            np.asarray(te["graduated"], dtype=np.float64).reshape(k, m),
                            np.asarray(te["reward"], dtype=np.float64).reshape(k, m),
                            matched_cands,
                            steps_done,
                            nn_forwards,
                            False,
                        )

                    max_h = self.config.max_rollout_steps
                    fused_max = 0 if max_h is None else max(1, int(max_h) - steps_done)
                    te, r_steps, r_fwd, timed_out = self._rollout_handle_to_end(
                        roll_handle, roll_model, deadline, max_steps=fused_max
                    )
                    steps_done += r_steps
                    nn_forwards += r_fwd
                    if timed_out or te is None:
                        return None, None, matched_cands, steps_done, nn_forwards, True
                    return (
                        np.asarray(te["graduated"], dtype=np.float64).reshape(k, m),
                        np.asarray(te["reward"], dtype=np.float64).reshape(k, m),
                        matched_cands,
                        steps_done,
                        nn_forwards,
                        False,
                    )
                finally:
                    if src_handle is not None:
                        src_handle.close()
                    if roll_handle is not None:
                        roll_handle.close()

            def _decide_two_ply(
                self,
                roll_model: NativeTinyNNModel | NativeNNModel,
                snapshot: PublicStateSnapshot,
                actions: Sequence[Any],
                rules: Any,
                budget: ModifierBudget,
                objective_cfg: TieredObjectiveConfig,
                *,
                q: np.ndarray,
                v_state: float,
                sp: np.ndarray,
                ap: np.ndarray,
                base_idx: int,
                cands: tuple[int, ...],
                reason: str,
                t0: float,
                deadline: float,
                allow_buy_note: bool = True,
            ) -> SearchDecision:
                lib = _require_lib()
                cfg = self.config
                m_out = max(2, int(cfg.two_ply_m_outer))
                k2_cap = max(2, int(cfg.two_ply_k2))
                m_in = max(2, int(cfg.two_ply_m_inner))
                inner_q_gap = float(cfg.two_ply_inner_q_gap)
                crn_seed = snapshot.public_fingerprint_seed(cfg.base_seed)
                inner_zgate = ZGateConfig(
                    z_g_thresh=1.5, min_dg=0.06, z_r_thresh=2.0, min_dr=2.5,
                    min_dg_for_r_override=-1e-6, se_g_floor=0.04, se_r_floor=1.0,
                    require_stage2_nonneg=False,
                )
                packed_setup = _extract_setup_pools_and_concerto(snapshot.setup, rules)
                obj_c = _pack_objective_config(objective_cfg, enforce_score_gate=False)

                def _spawn_inner(pub_snap: PublicSnapshotC, in_seed: int) -> NativeBatchSim:
                    p_D = packed_setup["pool_D"]
                    p_C = packed_setup["pool_C"]
                    p_N = packed_setup["pool_N"]
                    h_ptr = lib.stella_sim_spawn_from_public(
                        ctypes.byref(pub_snap),
                        len(p_D), p_D.ctypes.data_as(_C_INT32_P) if len(p_D) else None,
                        len(p_C), p_C.ctypes.data_as(_C_INT32_P) if len(p_C) else None,
                        len(p_N), p_N.ctypes.data_as(_C_INT32_P) if len(p_N) else None,
                        packed_setup["g_count"],
                        packed_setup["group_tier_offsets"].ctypes.data_as(_C_INT32_P),
                        packed_setup["tier_req_offsets"].ctypes.data_as(_C_INT32_P),
                        packed_setup["req_note_idx"].ctypes.data_as(_C_INT32_P),
                        packed_setup["req_cnt"].ctypes.data_as(_C_INT32_P),
                        packed_setup["tier_scores"].ctypes.data_as(_C_INT32_P),
                        ctypes.byref(obj_c),
                        int(budget.pot_budget),
                        int(budget.note_budget),
                        0, None, None, 0, None,
                        int(m_in),
                        ctypes.c_uint64(int(in_seed) & 0xFFFFFFFFFFFFFFFF),
                    )
                    if not h_ptr:
                        raise RuntimeError("stella_sim_spawn_from_public returned NULL for inner 2-ply child")
                    if not cfg.strict_live_events:
                        lib.stella_sim_set_strict_live_events(ctypes.c_void_p(h_ptr), 0)
                    if not allow_buy_note:
                        lib.stella_sim_set_allow_buy_note(ctypes.c_void_p(h_ptr), 0)
                    return NativeBatchSim(h_ptr, lib, int(m_in))

                backend_tag = "native_tiny_2ply" if getattr(roll_model, "is_tiny_rollout", False) else "native_2ply"
                src_handle = NativeBatchSim.spawn_from_public_state(
                    public_state_snapshot=snapshot,
                    preset_spec=snapshot.setup,
                    rules_table=rules,
                    objective_cfg=objective_cfg,
                    budget=budget,
                    num_particles=m_out,
                    crn_seed=crn_seed,
                    strict_live_events=cfg.strict_live_events,
                    allow_buy_note=bool(allow_buy_note),
                )
                roll_outer = None
                total_steps = 0
                total_fwd = 1
                deadline_hit = False
                try:
                    sim_idx_arr = _resolve_native_root_actions(src_handle, [actions[idx] for idx in cands])
                    valid_pairs = [(int(c), int(s)) for c, s in zip(cands, sim_idx_arr) if int(s) >= 0]
                    if sim_idx_arr.size < 2 or int(sim_idx_arr[0]) < 0 or len(valid_pairs) < 2:
                        return SearchDecision(
                            action_index=base_idx, base_action_index=base_idx,
                            override_applied=False, search_triggered=True, trigger_reason=reason,
                            q_values=q, v_state=v_state, state_probs=sp, action_probs=ap,
                            candidate_indices=cands, stage1_particles=0, stage2_particles=0,
                            rollout_steps=0, nn_forwards=1, deadline_hit=False,
                            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                            actual_backend="base_policy", fallback_reason="two_ply_action_mismatch",
                        )
                    matched_cands = tuple(c for c, _ in valid_pairs)
                    sim_cands = np.asarray([s for _, s in valid_pairs], dtype=np.int32)
                    k1 = len(matched_cands)

                    roll_outer = src_handle.clone_batch(k1)
                    src_handle.close()
                    src_handle = None

                    roll_outer.batch_step(
                        np.repeat(sim_cands, m_out),
                        active_indices=np.arange(k1 * m_out, dtype=np.int32),
                    )
                    total_steps += 1

                    while True:
                        active_outer = roll_outer.active_indices()
                        if active_outer.size == 0:
                            break
                        ac = roll_outer.status()["act_counts"][active_outer]
                        triv_mask = ac <= 1
                        if not bool(np.any(triv_mask)):
                            break
                        ti = active_outer[triv_mask]
                        roll_outer.batch_step(np.zeros(ti.size, dtype=np.int32), active_indices=ti)

                    if active_outer.size > 0:
                        if time.perf_counter() >= deadline:
                            deadline_hit = True
                        else:
                            enc_c = roll_outer.batch_encode_menus(active_indices=active_outer)
                            pred_c = roll_model.predict_batch(
                                enc_c["pure_rows"],
                                enc_c["pure_offsets"],
                                enc_c["cond_state"],
                                enc_c["cond_actions"],
                                enc_c["joint_to_pure"],
                                enc_c["act_offsets"],
                                rollout_only=False,
                                num_threads=cfg.num_threads,
                            )
                            total_fwd += int(active_outer.size)
                            q_c_all = pred_c["q"]
                            ao_c = enc_c["act_offsets"]
                            ca_c_all = enc_c["cond_actions"]

                            chosen_a2 = np.empty(active_outer.size, dtype=np.int32)
                            inner_queue: list[tuple[tuple[int, float], int, int, PublicSnapshotC, tuple[int, ...]]] = []
                            ins = EnvInspectC()
                            for pos, env_idx in enumerate(active_outer):
                                a0, a1 = int(ao_c[pos]), int(ao_c[pos + 1])
                                q_j = q_c_all[a0:a1]
                                ca_j = ca_c_all[a0:a1]
                                rc = lib.stella_sim_inspect_env(
                                    ctypes.c_void_p(roll_outer._handle), int(env_idx), ctypes.byref(ins)
                                )
                                if rc != 0:
                                    chosen_a2[pos] = int(np.argmax(q_j))
                                    continue
                                dist_j = _distinct_order_from_inspect(ins, q_j)
                                a2_base = dist_j[0] if dist_j else int(np.argmax(q_j))
                                chosen_a2[pos] = a2_base
                                if len(dist_j) < 2 or int(ins.pub.phase) not in _ALLOWED_INNER_PHASE_IDS:
                                    continue
                                lv0_in_non_base: list[int] = []
                                if self._force_include_lv0_must6_enabled():
                                    lv0_set = set(_find_lv0_must6_from_inspect(ins, snapshot.original_pools))
                                    lv0_in_non_base = [int(i) for i in dist_j[1:] if i in lv0_set]
                                q_gap_j = float(q_j[dist_j[0]] - q_j[dist_j[1]])
                                fatal_j = ca_j.shape[1] > 77 and bool((ca_j[:, 77] > 0.5).any())
                                reroll_close_j = False
                                if int(ins.pub.phase) == 5:
                                    for cand_i in dist_j[1:]:
                                        if int(ins.actions[cand_i * 5 + 0]) == 1 and (float(q_j[a2_base]) - float(q_j[cand_i])) <= 0.35:
                                            reroll_close_j = True
                                            break
                                if not (lv0_in_non_base or q_gap_j <= inner_q_gap or fatal_j or reroll_close_j):
                                    continue
                                c_cands = [a2_base]
                                base_qj = float(q_j[a2_base])
                                for cand_i in dist_j[1:]:
                                    if (base_qj - float(q_j[cand_i])) > 0.80:
                                        continue
                                    c_cands.append(int(cand_i))
                                    if len(c_cands) >= k2_cap:
                                        break
                                for lv0_i in lv0_in_non_base:
                                    if lv0_i not in c_cands:
                                        c_cands.append(int(lv0_i))
                                if len(c_cands) < 2:
                                    continue
                                pub_copy = PublicSnapshotC()
                                ctypes.memmove(ctypes.byref(pub_copy), ctypes.byref(ins.pub), ctypes.sizeof(PublicSnapshotC))
                                prio = (0 if lv0_in_non_base else (1 if fatal_j else 2), q_gap_j)
                                inner_queue.append((prio, pos, int(env_idx), pub_copy, tuple(c_cands)))

                            inner_queue.sort(key=lambda item: item[0])
                            outer_reserve_s = max(0.015, min(0.080, 0.25 * float(cfg.budget_ms) / 1000.0))
                            inner_deadline = deadline - outer_reserve_s

                            for _, pos, env_idx, pub_copy, c_cands in inner_queue:
                                if time.perf_counter() >= inner_deadline:
                                    break
                                in_seed = _independent_inner_seed(crn_seed, env_idx, pub_copy)
                                h_in_src = None
                                h_in = None
                                try:
                                    h_in_src = _spawn_inner(pub_copy, in_seed)
                                    k2_j = len(c_cands)
                                    h_in = h_in_src.clone_batch(k2_j)
                                    h_in_src.close()
                                    h_in_src = None
                                    h_in.batch_step(
                                        np.repeat(np.asarray(c_cands, dtype=np.int32), m_in),
                                        active_indices=np.arange(k2_j * m_in, dtype=np.int32),
                                    )
                                    te_in, in_steps, in_fwd, in_to = self._rollout_handle_to_end(
                                        h_in, roll_model, inner_deadline
                                    )
                                    total_steps += 1 + in_steps
                                    total_fwd += in_fwd
                                    if (not in_to) and te_in is not None:
                                        g_in = np.asarray(te_in["graduated"], dtype=np.float64).reshape(k2_j, m_in)
                                        r_in = np.asarray(te_in["reward"], dtype=np.float64).reshape(k2_j, m_in)
                                        ovr_in, best_k_in, _, _ = evaluate_paired_candidates(g_in, r_in, c_cands, inner_zgate)
                                        if ovr_in:
                                            chosen_a2[pos] = int(c_cands[best_k_in])
                                finally:
                                    if h_in_src is not None:
                                        h_in_src.close()
                                    if h_in is not None:
                                        h_in.close()

                            roll_outer.batch_step(chosen_a2, active_indices=active_outer)
                            total_steps += 1

                    te_out = None
                    if not deadline_hit:
                        if roll_outer.active_indices().size == 0:
                            te_out = roll_outer.batch_terminal_eval()
                        else:
                            te_out, out_steps, out_fwd, out_to = self._rollout_handle_to_end(
                                roll_outer, roll_model, deadline
                            )
                            total_steps += out_steps
                            total_fwd += out_fwd
                            if out_to or te_out is None:
                                deadline_hit = True

                    if deadline_hit or te_out is None:
                        return SearchDecision(
                            action_index=base_idx, base_action_index=base_idx,
                            override_applied=False, search_triggered=True, trigger_reason=reason,
                            q_values=q, v_state=v_state, state_probs=sp, action_probs=ap,
                            candidate_indices=matched_cands, stage1_particles=m_out, stage2_particles=m_in,
                            rollout_steps=total_steps, nn_forwards=total_fwd, deadline_hit=True,
                            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                            actual_backend="base_policy", fallback_reason="deadline_hit_two_ply",
                        )

                    g_out = np.asarray(te_out["graduated"], dtype=np.float64).reshape(k1, m_out)
                    r_out = np.asarray(te_out["reward"], dtype=np.float64).reshape(k1, m_out)
                    root_zgate = replace(cfg.zgate, require_stage2_nonneg=False)
                    ovr_r, best_k_r, z_r, stats_r = evaluate_paired_candidates(g_out, r_out, matched_cands, root_zgate)
                    chosen_idx = matched_cands[best_k_r] if ovr_r else base_idx
                    return SearchDecision(
                        action_index=int(chosen_idx), base_action_index=base_idx,
                        override_applied=bool(ovr_r), search_triggered=True, trigger_reason=reason,
                        q_values=q, v_state=v_state, state_probs=sp, action_probs=ap,
                        candidate_indices=matched_cands, stage1_particles=m_out, stage2_particles=m_in,
                        rollout_steps=total_steps, nn_forwards=total_fwd, deadline_hit=False,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        challenger_stats=stats_r, chosen_z=float(z_r if ovr_r else 0.0),
                        actual_backend=backend_tag,
                    )
                finally:
                    if src_handle is not None:
                        src_handle.close()
                    if roll_outer is not None:
                        roll_outer.close()

            def decide_maa(
                self,
                core_state: Any,
                actions: Sequence[Any],
                *,
                preset: Any = None,
                note_context: Mapping[str, Any] | None = None,
                visible_items: Sequence[Mapping[str, Any]] | None = None,
                pot_budget: int = 5,
                note_budget: int = 15,
                rules: Any = None,
                event_tie_break_last: bool = False,
                allow_buy_note: bool | None = None,
                objective_cfg: TieredObjectiveConfig = DEFAULT_UNIVERSAL_OBJECTIVE,
            ) -> SearchDecision:
                t0 = time.perf_counter()
                deadline = t0 + max(1.0, float(self.config.budget_ms) - float(self.config.safety_margin_ms)) / 1000.0
                actions = tuple(actions)
                use_rules = rules if rules is not None else get_default_note_rules()
                budget = ModifierBudget(pot_budget=int(pot_budget), note_budget=int(note_budget))
                eff_allow_buy_note = (
                    getattr(self.config, "allow_buy_note", True)
                    if allow_buy_note is None
                    else bool(allow_buy_note)
                )

                joint_state = make_joint_state_view(
                    core_state,
                    note_context=note_context,
                    visible_items=visible_items,
                    rules=use_rules,
                )
                disc_ids = tuple(getattr(joint_state.setup, "main_disc_ids", ()) or ())
                concerto_groups = extract_concerto_tables(use_rules, disc_ids) if len(disc_ids) == 3 else ()
                discs_complete = len(disc_ids) == 3 and len(concerto_groups) == 6
                c_status = "known" if discs_complete else "unknown"

                feat = encode_joint_menu(joint_state, actions, use_rules, budget, preset=preset)
                pred = self.policy.predict_encoded(feat)
                q = np.asarray(pred["q"], dtype=np.float32)
                v_state = float(pred["v_state"])
                sp = np.asarray(pred["state_probs"], dtype=np.float32)
                ap = np.asarray(pred["action_probs"], dtype=np.float32)

                if event_tie_break_last and str(core_state.phase) == "EVENT":
                    base_idx = max(range(len(q)), key=lambda i: (float(q[i]), i))
                else:
                    base_idx = int(np.argmax(q))

                if not discs_complete:
                    return SearchDecision(
                        action_index=base_idx, base_action_index=base_idx,
                        override_applied=False, search_triggered=False,
                        trigger_reason="incomplete_main_discs",
                        q_values=q, v_state=v_state, state_probs=np.zeros_like(sp), action_probs=ap,
                        candidate_indices=(base_idx,), stage1_particles=0, stage2_particles=0,
                        rollout_steps=0, nn_forwards=1, deadline_hit=False,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        actual_backend="pure_potential_fallback",
                        fallback_reason="incomplete_main_discs",
                        concerto_status="unknown",
                    )

                trig = self.config.trigger
                floor = int(core_state.floor)
                phase = str(core_state.phase)
                if (
                    len(actions) < max(2, int(trig.min_actions))
                    or phase not in trig.enabled_phases
                    or not (int(trig.min_floor) <= floor <= int(trig.max_floor))
                ):
                    reason = (
                        f"floor_filtered:{floor}"
                        if not (int(trig.min_floor) <= floor <= int(trig.max_floor))
                        else f"phase_filtered:{phase}"
                    )
                    return SearchDecision(
                        action_index=base_idx, base_action_index=base_idx,
                        override_applied=False, search_triggered=False, trigger_reason=reason,
                        q_values=q, v_state=v_state, state_probs=sp, action_probs=ap,
                        candidate_indices=(base_idx,), stage1_particles=0, stage2_particles=0,
                        rollout_steps=0, nn_forwards=1, deadline_hit=False,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        actual_backend="base_policy", fallback_reason=reason,
                        concerto_status=c_status,
                    )

                orig_pools = getattr(preset, "pools", None) if preset is not None else None
                preset_lead = getattr(preset, "lead_element", None) if preset is not None else None
                snapshot = PublicStateSnapshot.from_maa_state(
                    core_state,
                    original_pools=orig_pools,
                    note_context=note_context,
                    visible_items=visible_items,
                    lead_element=preset_lead,
                    rules=use_rules,
                )
                distinct_order = self._distinct_ordered_indices(snapshot, actions, q, base_idx)

                f20_fallback_reason = ""
                # 可选 F20 低币无补货零泄漏精确 Expectimax 快速路径（纯 Python + NumPy，缺失 DLL 亦可运行）
                if (
                    self.config.use_f20_exact
                    and str(snapshot.core.phase) == "SHOP"
                    and int(snapshot.core.shopOrdinal) == 4
                    and int(snapshot.core.restocks) == 0
                    and str(snapshot.core.shopReturnPhase) == "END"
                    and len(distinct_order) >= 2
                ):
                    ex = solve_f20_exact(
                        snapshot, actions, use_rules, budget, objective_cfg, allow_buy_note=eff_allow_buy_note
                    )
                    if ex.solved and 0 <= ex.best_action_index < len(actions):
                        best_i = int(ex.best_action_index)
                        base_r = float(ex.q_reward[base_idx])
                        best_r = float(ex.q_reward[best_i])
                        base_g = float(ex.p_grad[base_idx])
                        best_g = float(ex.p_grad[best_i])
                        improved = (best_r > base_r + 1e-9) or (
                            abs(best_r - base_r) <= 1e-9 and best_g > base_g + 1e-9
                        )
                        chosen_i = best_i if improved else base_idx
                        return SearchDecision(
                            action_index=chosen_i, base_action_index=base_idx,
                            override_applied=(chosen_i != base_idx), search_triggered=True,
                            trigger_reason=f"f20_exact:{ex.exact_mode}",
                            q_values=q, v_state=v_state, state_probs=sp, action_probs=ap,
                            candidate_indices=tuple(distinct_order), stage1_particles=0, stage2_particles=0,
                            rollout_steps=0, nn_forwards=1, deadline_hit=False,
                            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                            chosen_z=float("inf") if chosen_i != base_idx else 0.0,
                            actual_backend="f20_exact", concerto_status=c_status,
                        )
                    f20_fallback_reason = f"f20_exact:{getattr(ex, 'reason', 'unsolved')}"

                lv0_must6 = (
                    _find_lv0_must6_action_indices(snapshot, actions)
                    if self._force_include_lv0_must6_enabled()
                    else ()
                )
                triggered, reason = self._check_trigger(snapshot, actions, feat, q, distinct_order, lv0_must6)
                if not triggered:
                    return SearchDecision(
                        action_index=base_idx, base_action_index=base_idx,
                        override_applied=False, search_triggered=False, trigger_reason=reason,
                        q_values=q, v_state=v_state, state_probs=sp, action_probs=ap,
                        candidate_indices=(base_idx,), stage1_particles=0, stage2_particles=0,
                        rollout_steps=0, nn_forwards=1, deadline_hit=False,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        actual_backend="base_policy", fallback_reason=f20_fallback_reason or reason,
                        concerto_status=c_status,
                    )

                roll_model = self._ensure_rollout_model()
                if roll_model is None:
                    fb = self._tiny_nn_init_error or self._nn_init_error or "native_unavailable_fallback"
                    return SearchDecision(
                        action_index=base_idx, base_action_index=base_idx,
                        override_applied=False, search_triggered=False,
                        trigger_reason="native_unavailable_fallback",
                        q_values=q, v_state=v_state, state_probs=sp, action_probs=ap,
                        candidate_indices=(base_idx,), stage1_particles=0, stage2_particles=0,
                        rollout_steps=0, nn_forwards=1, deadline_hit=False,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        actual_backend="base_policy", fallback_reason=fb,
                        concerto_status=c_status,
                    )

                backend_tag = "native_tiny" if getattr(roll_model, "is_tiny_rollout", False) else "native_fused"

                eff_top_k, m1, m2 = self._resolve_floor_budget(floor)
                cands = self._select_candidates(q, distinct_order, eff_top_k, forced_indices=lv0_must6)
                if len(cands) <= 1:
                    return SearchDecision(
                        action_index=base_idx, base_action_index=base_idx,
                        override_applied=False, search_triggered=False,
                        trigger_reason="single_candidate_after_prune",
                        q_values=q, v_state=v_state, state_probs=sp, action_probs=ap,
                        candidate_indices=cands, stage1_particles=0, stage2_particles=0,
                        rollout_steps=0, nn_forwards=1, deadline_hit=False,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        actual_backend="base_policy", fallback_reason="single_candidate_after_prune",
                        concerto_status=c_status,
                    )

                if self.config.two_ply_enabled and floor >= int(self.config.two_ply_min_floor):
                    try:
                        return self._decide_two_ply(
                            roll_model, snapshot, actions, use_rules, budget, objective_cfg,
                            q=q, v_state=v_state, sp=sp, ap=ap, base_idx=base_idx, cands=cands,
                            reason=reason, t0=t0, deadline=deadline, allow_buy_note=eff_allow_buy_note,
                        )
                    except RuntimeError as exc:
                        return SearchDecision(
                            action_index=base_idx, base_action_index=base_idx,
                            override_applied=False, search_triggered=True, trigger_reason=reason,
                            q_values=q, v_state=v_state, state_probs=sp, action_probs=ap,
                            candidate_indices=cands, stage1_particles=0, stage2_particles=0,
                            rollout_steps=0, nn_forwards=1, deadline_hit=False,
                            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                            actual_backend="base_policy", fallback_reason=f"native_runtime_error:{exc}",
                            concerto_status=c_status,
                        )

                crn_seed = snapshot.public_fingerprint_seed(self.config.base_seed)
                try:
                    g1, r1, cands, steps1, fwd1, hit1 = self._rollout_candidates(
                        roll_model, snapshot, actions, use_rules, budget, objective_cfg, cands, m1, crn_seed, deadline,
                        allow_buy_note=eff_allow_buy_note,
                    )
                except RuntimeError as exc:
                    return SearchDecision(
                        action_index=base_idx, base_action_index=base_idx,
                        override_applied=False, search_triggered=True, trigger_reason=reason,
                        q_values=q, v_state=v_state, state_probs=sp, action_probs=ap,
                        candidate_indices=cands, stage1_particles=0, stage2_particles=0,
                        rollout_steps=0, nn_forwards=1, deadline_hit=False,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        actual_backend="base_policy", fallback_reason=f"native_runtime_error:{exc}",
                        concerto_status=c_status,
                    )
                total_steps = steps1
                total_fwd = 1 + fwd1

                if g1 is None or r1 is None:
                    return SearchDecision(
                        action_index=base_idx, base_action_index=base_idx,
                        override_applied=False, search_triggered=True, trigger_reason=reason,
                        q_values=q, v_state=v_state, state_probs=sp, action_probs=ap,
                        candidate_indices=cands, stage1_particles=0, stage2_particles=0,
                        rollout_steps=total_steps, nn_forwards=total_fwd, deadline_hit=bool(hit1),
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        actual_backend="base_policy",
                        fallback_reason="deadline_hit_stage1" if hit1 else (f20_fallback_reason or "rollout_aborted_stage1"),
                        concerto_status=c_status,
                    )

                ovr1, best_k1, z1, stats1 = evaluate_paired_candidates(g1, r1, cands, self.config.zgate)
                if not self.config.two_stage or int(m2) <= 0:
                    chosen_idx = cands[best_k1] if ovr1 else base_idx
                    return SearchDecision(
                        action_index=int(chosen_idx), base_action_index=base_idx,
                        override_applied=bool(ovr1), search_triggered=True, trigger_reason=reason,
                        q_values=q, v_state=v_state, state_probs=sp, action_probs=ap,
                        candidate_indices=cands, stage1_particles=m1, stage2_particles=0,
                        rollout_steps=total_steps, nn_forwards=total_fwd, deadline_hit=hit1,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        challenger_stats=stats1, chosen_z=float(z1 if ovr1 else 0.0),
                        actual_backend=backend_tag, fallback_reason=f20_fallback_reason,
                        concerto_status=c_status,
                    )

                screened = [(ci + 1, st) for ci, st in enumerate(stats1) if st.passes_screen]
                if not screened:
                    return SearchDecision(
                        action_index=base_idx, base_action_index=base_idx,
                        override_applied=False, search_triggered=True, trigger_reason=reason,
                        q_values=q, v_state=v_state, state_probs=sp, action_probs=ap,
                        candidate_indices=cands, stage1_particles=m1, stage2_particles=0,
                        rollout_steps=total_steps, nn_forwards=total_fwd, deadline_hit=hit1,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        challenger_stats=stats1, chosen_z=0.0,
                        actual_backend=backend_tag, fallback_reason=f20_fallback_reason,
                        concerto_status=c_status,
                    )

                best_screen_k, _ = max(screened, key=lambda pair: (pair[1].mean_dg, pair[1].mean_dr))
                pair_cands = (cands[0], cands[best_screen_k])
                try:
                    g2, r2, pair_cands, steps2, fwd2, hit2 = self._rollout_candidates(
                        roll_model, snapshot, actions, use_rules, budget, objective_cfg, pair_cands, m2, crn_seed + m1, deadline,
                        allow_buy_note=eff_allow_buy_note,
                    )
                except RuntimeError as exc:
                    return SearchDecision(
                        action_index=base_idx, base_action_index=base_idx,
                        override_applied=False, search_triggered=True, trigger_reason=reason,
                        q_values=q, v_state=v_state, state_probs=sp, action_probs=ap,
                        candidate_indices=cands, stage1_particles=m1, stage2_particles=0,
                        rollout_steps=total_steps, nn_forwards=total_fwd, deadline_hit=False,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        challenger_stats=stats1, chosen_z=0.0,
                        actual_backend="base_policy", fallback_reason=f"native_runtime_error:{exc}",
                        concerto_status=c_status,
                    )
                total_steps += steps2
                total_fwd += fwd2

                if g2 is None or r2 is None:
                    return SearchDecision(
                        action_index=base_idx, base_action_index=base_idx,
                        override_applied=False, search_triggered=True, trigger_reason=reason,
                        q_values=q, v_state=v_state, state_probs=sp, action_probs=ap,
                        candidate_indices=cands, stage1_particles=m1, stage2_particles=0,
                        rollout_steps=total_steps, nn_forwards=total_fwd, deadline_hit=True,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        challenger_stats=stats1, chosen_z=0.0,
                        actual_backend="base_policy", fallback_reason="deadline_hit_stage2",
                        concerto_status=c_status,
                    )

                g_pair = np.concatenate((g1[[0, best_screen_k], :], g2), axis=1)
                r_pair = np.concatenate((r1[[0, best_screen_k], :], r2), axis=1)
                ovr_final, best_k_final, z_final, stats_final = evaluate_paired_candidates(
                    g_pair, r_pair, pair_cands, self.config.zgate
                )
                if ovr_final and self.config.zgate.require_stage2_nonneg:
                    s2_dg = float((g2[1] - g2[0]).mean())
                    s2_dr = float((r2[1] - r2[0]).mean())
                    if s2_dg < -1e-6 or (abs(s2_dg) <= 1e-6 and s2_dr <= 0.0):
                        ovr_final = False
                        best_k_final = 0
                        z_final = 0.0

                chosen_idx = pair_cands[best_k_final] if ovr_final else base_idx
                return SearchDecision(
                    action_index=int(chosen_idx), base_action_index=base_idx,
                    override_applied=bool(ovr_final), search_triggered=True, trigger_reason=reason,
                    q_values=q, v_state=v_state, state_probs=sp, action_probs=ap,
                    candidate_indices=pair_cands, stage1_particles=m1, stage2_particles=m2,
                    rollout_steps=total_steps, nn_forwards=total_fwd, deadline_hit=bool(hit1 or hit2),
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    challenger_stats=stats_final, chosen_z=float(z_final if ovr_final else 0.0),
                    actual_backend=backend_tag, fallback_reason=f20_fallback_reason,
                    concerto_status=c_status,
                )


        __all__ = [
            "ChallengerStats",
            "MaaNativeSearcher",
            "OnlineSearchConfig",
            "PublicStateSnapshot",
            "SEARCH_PRESETS",
            "SearchDecision",
            "SearchTriggerConfig",
            "ZGateConfig",
            "evaluate_paired_candidates",
            "make_search_preset",
        ]
        '''
    )


def _render_advisor_py() -> str:
    return textwrap.dedent(
        '''\
        """终局「臻藏之酿 (0/5)」+「万籁之音 (0/15)」精确修补方案生成器（自包含纯 Python）。"""
        from __future__ import annotations

        from dataclasses import dataclass
        from typing import Any, Mapping, Sequence

        from .features import (
            MELODY_TO_NOTE_ID,
            NOTE_NAMES_CN_DETAIL,
            extract_disc_ids,
            load_note_rules_db,
            parse_note_counts,
        )
        from .modifiers import (
            MAX_POTENTIAL_LEVEL,
            NOTE_IDS,
            NOTE_INDEX,
            NoteModifyResult,
            PotentialItem,
            PotentialModifyResult,
            items_from_state,
            optimize_notes_with_melody,
            optimize_potentials_with_brew,
            parse_maa_note_counts as parse_note_counts,
        )

        ROLE_NAMES_CN = {1: "主控", 2: "援护1", 3: "援护2"}
        QUALITY_NAMES_CN = {1: "稀有", 2: "普通"}
        _NAME_FIELD_PRIORITY = ("name_zh_cn", "name_zh_tw", "name", "name_ja_jp", "name_en_us")


        def concerto_tables_from_maa_discs(
            disc_ids: Sequence[int],
            *,
            rules_path: str | None = None,
        ) -> tuple[tuple[tuple[tuple[int, int], ...], ...], list[str]]:
            db = load_note_rules_db(rules_path)
            groups: list[tuple[tuple[tuple[int, int], ...], ...]] = []
            names: list[str] = []
            for did in disc_ids:
                disc = db["discs"].get(int(did))
                if disc is None:
                    continue
                disc_zh = disc.get("name_zh", str(did))
                for gid in disc.get("secondary_group_ids", []):
                    tiers = db["concerto_groups"].get(str(gid), [])
                    cname = db["concerto_names"].get(str(gid), {}).get("name_zh", f"协奏{gid}")
                    names.append(f"{disc_zh}·{cname}")
                    tiers_sorted = sorted(tiers, key=lambda t: int(t["level"]))
                    level_reqs = []
                    for t in tiers_sorted:
                        if int(t.get("level", 0)) <= 0:
                            continue
                        need = t.get("need", {})
                        reqs = tuple(
                            (NOTE_INDEX[MELODY_TO_NOTE_ID[m]], int(cnt))
                            for m, cnt in need.items()
                            if m in MELODY_TO_NOTE_ID and int(cnt) > 0
                        )
                        level_reqs.append(reqs)
                    groups.append(tuple(level_reqs))
            return tuple(groups), names


        def _pick_cn_name(entry: Mapping[str, Any], fallback: str) -> str:
            for field in _NAME_FIELD_PRIORITY:
                val = entry.get(field)
                if isinstance(val, str) and val.strip():
                    return val.strip()
            return fallback


        def extract_labeled_items_from_tracker(tracker) -> tuple[tuple[PotentialItem, ...], dict[int, str]]:
            preset_data = getattr(tracker, "preset_data", None)
            party = preset_data.get("party") if isinstance(preset_data, Mapping) else None
            identity_levels = getattr(tracker, "identity_levels", None)
            if not party or not isinstance(identity_levels, Mapping):
                state = getattr(tracker, "state", None)
                if state is None:
                    return (), {}
                return items_from_state(state.H, state.pools), {}

            items: list[PotentialItem] = []
            labels: dict[int, str] = {}
            slot_id = 0
            for idx, member in enumerate(party, 1):
                role = int(member.get("role", idx))
                member_name = _pick_cn_name(member, ROLE_NAMES_CN.get(role, f"角色{role}"))
                targets = member.get("targets") or ()
                for card_idx, card in enumerate(targets, 1):
                    if card.get("rarity_class") == "core":
                        continue
                    quality = 1 if card.get("rarity_class") == "rare" else 2
                    target = int(card.get("target_level", 0))
                    identity = card.get("identity")
                    if identity is None:
                        identity = card.get("potential_id")
                    if identity is None:
                        identity = card.get("local_identity") or card.get("id")
                    actual = int(identity_levels.get((role, identity), 0)) if identity is not None else 0
                    items.append(
                        PotentialItem(
                            slot_id=slot_id,
                            role=role,
                            quality=quality,
                            target=target,
                            actual=actual,
                            must_max6=(target == MAX_POTENTIAL_LEVEL),
                        )
                    )
                    card_name = _pick_cn_name(card, f"{QUALITY_NAMES_CN.get(quality, '')}潜能#{card_idx}")
                    labels[slot_id] = f"{member_name}·{card_name}"
                    slot_id += 1
            return tuple(items), labels


        @dataclass(frozen=True)
        class PostRunPlan:
            pot_budget: int
            note_budget: int
            brew: PotentialModifyResult
            melody: NoteModifyResult
            brew_downs: tuple[tuple[str, int, int, int], ...]
            brew_ups: tuple[tuple[str, int, int, int], ...]
            unacquired_must6: tuple[str, ...]
            melody_downs: tuple[tuple[str, int, int, int], ...]
            melody_ups: tuple[tuple[str, int, int, int], ...]
            concerto_summary: tuple[tuple[str, int, int], ...]
            graduated_before: bool
            graduated_after: bool
            concerto_status: str = "known"


        def build_postrun_plan(
            items: Sequence[PotentialItem],
            notes: Sequence[int],
            main_disc_ids: Sequence[int],
            *,
            pot_budget: int = 5,
            note_budget: int = 15,
            slot_labels: Mapping[int, str] | None = None,
            rules_path: str | None = None,
        ) -> PostRunPlan:
            items = tuple(items)
            notes = tuple(int(x) for x in notes)
            disc_ids = tuple(int(d) for d in main_disc_ids if int(d) > 0)
            brew = optimize_potentials_with_brew(items, budget=int(pot_budget))
            groups, conc_names = concerto_tables_from_maa_discs(disc_ids, rules_path=rules_path)
            discs_complete = (len(disc_ids) == 3 and len(groups) == 6)
            if discs_complete:
                melody = optimize_notes_with_melody(notes, groups, budget=int(note_budget))
                concerto_status = "known"
            else:
                melody = optimize_notes_with_melody(notes, (), budget=0)
                concerto_status = "unknown"

            def _label(it: PotentialItem) -> str:
                if slot_labels and it.slot_id in slot_labels:
                    return str(slot_labels[it.slot_id])
                r = ROLE_NAMES_CN.get(it.role, f"角色{it.role}")
                q = QUALITY_NAMES_CN.get(it.quality, "")
                tag = "必满6" if it.must_max6 else (f"目标{it.target}" if it.target > 0 else "非目标")
                return f"{r}·{q}#{it.slot_id}({tag})"

            brew_downs = []
            brew_ups = []
            unacq = []
            for it, orig, mod, d in zip(items, brew.original_levels, brew.modified_levels, brew.deltas):
                lbl = _label(it)
                if it.must_max6 and orig == 0:
                    unacq.append(lbl)
                if d < 0:
                    brew_downs.append((lbl, orig, mod, d))
                elif d > 0:
                    brew_ups.append((lbl, orig, mod, d))

            mel_downs = []
            mel_ups = []
            for idx, (orig, mod, d) in enumerate(zip(melody.original_notes, melody.modified_notes, melody.deltas)):
                if d == 0:
                    continue
                n_name = NOTE_NAMES_CN_DETAIL.get(NOTE_IDS[idx], str(NOTE_IDS[idx]))
                if d < 0:
                    mel_downs.append((n_name, orig, mod, d))
                else:
                    mel_ups.append((n_name, orig, mod, d))

            conc_sum = tuple(
                (conc_names[i] if i < len(conc_names) else f"协奏#{i+1}", lb, la)
                for i, (lb, la) in enumerate(zip(melody.concerto_levels_before, melody.concerto_levels_after))
            )
            return PostRunPlan(
                pot_budget=int(pot_budget),
                note_budget=int(note_budget),
                brew=brew,
                melody=melody,
                brew_downs=tuple(brew_downs),
                brew_ups=tuple(brew_ups),
                unacquired_must6=tuple(unacq),
                melody_downs=tuple(mel_downs),
                melody_ups=tuple(mel_ups),
                concerto_summary=conc_sum,
                graduated_before=bool(discs_complete and brew.all_must6_maxed_before and melody.all_lv1_before),
                graduated_after=bool(discs_complete and brew.all_must6_maxed_after and melody.all_lv1_after),
                concerto_status=concerto_status,
            )


        def format_postrun_plan(plan: PostRunPlan) -> str:
            c_unknown = getattr(plan, "concerto_status", "known") == "unknown"
            if c_unknown:
                status = "【协奏信息缺失：仅纯潜能评估】"
            elif plan.graduated_after:
                status = "【T0 达标毕业】"
            else:
                status = "【未达成全毕业】"
            lines = [
                f"=== 星塔终局修补建议 {status} ===",
                f"潜能必满6: {plan.brew.must6_maxed_before}/{plan.brew.must6_total} -> {plan.brew.must6_maxed_after}/{plan.brew.must6_total} "
                f"(臻藏之酿调动 {plan.brew.points_moved}/{plan.pot_budget})",
            ]
            if c_unknown:
                lines.append("⚠ 主秘纹识别不全（不足 3 张或协奏表缺失），状态标为 unknown，已禁用联合毕业判定与万籁之音修补")
            else:
                lines.append(
                    f"协奏全1级: {plan.melody.lv1_count_before}/{plan.melody.total_groups} -> {plan.melody.lv1_count_after}/{plan.melody.total_groups} "
                    f"(万籁之音调动 {plan.melody.notes_moved}/{plan.note_budget})"
                )
            if plan.unacquired_must6:
                lines.append("⚠ 未解锁(0级)，臻藏之酿无法修补: " + "、".join(plan.unacquired_must6))
            if plan.brew_downs or plan.brew_ups:
                lines.append("【臻藏之酿操作】")
                for lbl, o, m, d in plan.brew_downs:
                    lines.append(f"  ↓ {lbl}: Lv.{o} -> Lv.{m} ({d:+d})")
                for lbl, o, m, d in plan.brew_ups:
                    lines.append(f"  ↑ {lbl}: Lv.{o} -> Lv.{m} ({d:+d})")
            if plan.melody_downs or plan.melody_ups:
                lines.append("【万籁之音操作】")
                for lbl, o, m, d in plan.melody_downs:
                    lines.append(f"  ↓ {lbl}: {o} -> {m} ({d:+d})")
                for lbl, o, m, d in plan.melody_ups:
                    lines.append(f"  ↑ {lbl}: {o} -> {m} ({d:+d})")
            if plan.concerto_summary:
                lines.append("【协奏最终等级】")
                for cname, lb, la in plan.concerto_summary:
                    lines.append(f"  · {cname}: Lv.{lb} -> Lv.{la}")
            return "\\n".join(lines)


        def build_postrun_plan_from_tracker(
            tracker,
            note_inventory: Mapping[str, Any] | Sequence[int] | None,
            main_discs: Sequence[Any] | None,
            *,
            pot_budget: int = 5,
            note_budget: int = 15,
            rules_path: str | None = None,
        ) -> tuple[PostRunPlan, str]:
            items, labels = extract_labeled_items_from_tracker(tracker)
            notes = parse_note_counts(note_inventory)
            disc_ids = extract_disc_ids(main_discs)
            plan = build_postrun_plan(
                items,
                notes,
                disc_ids,
                pot_budget=pot_budget,
                note_budget=note_budget,
                slot_labels=labels,
                rules_path=rules_path,
            )
            return plan, format_postrun_plan(plan)
        '''
    )


def _render_init_py() -> str:
    return textwrap.dedent(
        '''\
        """自包含纯 NumPy 联合抓牌、在线搜索与终局修补引擎（v4 172/88 + Tiny-Net + F20 精确求解，零外部路径依赖）。"""
        from __future__ import annotations

        import json
        from pathlib import Path
        from typing import Any

        from .advisor import (
            PostRunPlan,
            build_postrun_plan,
            build_postrun_plan_from_tracker,
            concerto_tables_from_maa_discs,
            extract_labeled_items_from_tracker,
            format_postrun_plan,
        )
        from .event_parity import (
            ALL_EVENT_IDS,
            EVENTS_ALLOWING_SKIP,
            EVENTS_ALLOWING_SKIP_BITMASK,
            EVENTS_MANDATORY_CHOICE,
            LIVE_EVENT_SPECS,
            LiveEventSpec,
            align_joint_to_pure_indices,
            event_allows_skip,
            filter_live_event_actions,
        )
        from .f20_exact import F20ExactResult, solve_f20_exact
        from .features import (
            COND_ACTION_DIM,
            COND_STATE_DIM,
            DEFAULT_NOTE_BASE_PRICE_PER_QTY,
            MELODY_TO_NOTE_ID,
            NOTE_ID_TO_MELODY,
            NOTE_NAMES_CN,
            NOTE_NAMES_CN_DETAIL,
            TOWER_ELEMENT_NOTE_IDS,
            MaaNoteRules,
            build_shop_goods,
            encode_joint_menu,
            encode_pure_actions,
            extract_disc_ids,
            get_default_note_rules,
            make_joint_state_view,
            parse_note_counts,
        )
        from .modifiers import (
            DEFAULT_NOTE_BUDGET,
            DEFAULT_POTENTIAL_BUDGET,
            MAX_MODIFIED_NOTE_COUNT,
            MAX_POTENTIAL_LEVEL,
            NOTE_IDS,
            NOTE_INDEX,
            ModifierBudget,
            NoteModifyResult,
            PotentialItem,
            PotentialModifyResult,
            extract_concerto_tables,
            items_from_state,
            optimize_notes_with_melody,
            optimize_potentials_with_brew,
            parse_maa_note_counts as parse_note_counts,
        )
        from .native_sim import (
            DEFAULT_UNIVERSAL_OBJECTIVE,
            EXPECTED_ABI_VERSION,
            NativeBatchSim,
            NativeNNModel,
            NativeTinyNNModel,
            TieredObjectiveConfig,
            is_native_sim_available,
            native_nn_cpu_caps,
            reload_native_sim_lib,
        )
        from .online_search import (
            SEARCH_PRESETS,
            MaaNativeSearcher,
            OnlineSearchConfig,
            PublicStateSnapshot,
            SearchDecision,
            make_search_preset,
        )
        from .policy import EXPORT_FORMAT_VERSION, NumpyConditionedJointPolicy
        from .tiny_rollout import (
            TINY_ARCH_VERSION,
            TINY_EXPORT_FORMAT,
            BatchedTinyRolloutPolicy,
            count_tiny_params,
            export_tiny_to_npz,
        )

        DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


        def load_joint_config(plugin_root: str | Path | None = None) -> dict[str, Any]:
            """读取 joint_engine/config.json；若缺失则返回安全关闭默认配置。"""
            cfg_path = (
                Path(plugin_root) / "joint_engine" / "config.json"
                if plugin_root is not None
                else DEFAULT_CONFIG_PATH
            )
            if not cfg_path.exists():
                return {
                    "enabled": False,
                    "model_profile": "cadenza_v2",
                    "checkpoints": {},
                    "tiny_rollout_npz": None,
                    "pot_budget": 5,
                    "note_budget": 15,
                    "enable_shop_note_buying": False,
                    "online_search": {
                        "enabled": False,
                        "preset": "f19_20_hybrid_500ms",
                        "tiny_rollout_npz": None,
                        "budget_ms": 500,
                        "safety_margin_ms": 30,
                        "num_threads": 4,
                        "precision": "fp32",
                        "min_floor": 19,
                        "use_f20_exact": None,
                        "allow_timeout_override": False,
                    },
                    "early_reset": {"enabled": False, "floor": 11, "threshold": 0.25},
                    "print_postrun_plan": False,
                }
            return json.loads(cfg_path.read_text(encoding="utf-8-sig"))


        def resolve_checkpoint_path(
            profile: str,
            config: dict[str, Any],
            plugin_root: str | Path,
        ) -> Path | None:
            rel = (config.get("checkpoints") or {}).get(profile)
            if not rel:
                return None
            path = Path(rel)
            if not path.is_absolute():
                path = Path(plugin_root) / path
            return path


        def resolve_tiny_rollout_path(
            config: dict[str, Any],
            plugin_root: str | Path,
            profile: str | None = None,
        ) -> Path | None:
            os_cfg = config.get("online_search") or {}
            rel: Any = None
            has_explicit = False
            if profile is not None:
                prof_ovr = (os_cfg.get("profile_overrides") or {}).get(profile)
                if isinstance(prof_ovr, dict) and "tiny_rollout_npz" in prof_ovr:
                    rel = prof_ovr.get("tiny_rollout_npz")
                    has_explicit = True
                elif isinstance(config.get("tiny_rollout_checkpoints"), dict) and profile in config["tiny_rollout_checkpoints"]:
                    rel = config["tiny_rollout_checkpoints"].get(profile)
                    has_explicit = True
            if not has_explicit:
                rel = os_cfg.get("tiny_rollout_npz") or config.get("tiny_rollout_npz")
            if not rel:
                return None
            path = Path(rel)
            if not path.is_absolute():
                path = Path(plugin_root) / path
            return path


        def resolve_online_search_config(
            profile: str,
            config: dict[str, Any],
            plugin_root: str | Path,
        ) -> tuple[str, OnlineSearchConfig]:
            os_cfg = config.get("online_search") if isinstance(config.get("online_search"), dict) else {}
            prof_ovr = (os_cfg.get("profile_overrides") or {}).get(profile)
            prof_ovr = prof_ovr if isinstance(prof_ovr, dict) else {}

            preset_name = str(prof_ovr.get("preset") or os_cfg.get("preset") or "v4_tiny_500ms")
            preset_meta = (os_cfg.get("presets") or {}).get(preset_name)
            preset_meta = preset_meta if isinstance(preset_meta, dict) else {}

            def _pick(key: str, default: Any) -> Any:
                if key in prof_ovr and prof_ovr[key] is not None:
                    return prof_ovr[key]
                if "preset" in prof_ovr and key in preset_meta and preset_meta[key] is not None:
                    return preset_meta[key]
                if key in os_cfg and os_cfg[key] is not None:
                    return os_cfg[key]
                if key in preset_meta and preset_meta[key] is not None:
                    return preset_meta[key]
                return default

            budget_ms = _pick("budget_ms", None)
            safety_margin_ms = _pick("safety_margin_ms", None)
            min_floor = _pick("min_floor", None)
            use_f20_exact = _pick("use_f20_exact", None)
            num_threads = int(_pick("num_threads", 4))
            precision = str(_pick("precision", "fp32"))
            allow_timeout_override = bool(_pick("allow_timeout_override", False))

            tiny_path = resolve_tiny_rollout_path(config, plugin_root, profile=profile)
            tiny_str = str(tiny_path) if tiny_path is not None else None
            search_cfg = make_search_preset(
                preset_name,
                budget_ms=float(budget_ms) if budget_ms is not None else None,
                safety_margin_ms=float(safety_margin_ms) if safety_margin_ms is not None else None,
                num_threads=num_threads,
                precision=precision,
                min_floor=int(min_floor) if min_floor is not None else None,
                allow_timeout_override=allow_timeout_override,
                use_f20_exact=bool(use_f20_exact) if use_f20_exact is not None else None,
                allow_buy_note=bool(config.get("enable_shop_note_buying", True)),
                tiny_rollout_npz=tiny_str,
            )
            return preset_name, search_cfg


        __all__ = [
            "ALL_EVENT_IDS",
            "BatchedTinyRolloutPolicy",
            "COND_ACTION_DIM",
            "COND_STATE_DIM",
            "DEFAULT_CONFIG_PATH",
            "DEFAULT_NOTE_BASE_PRICE_PER_QTY",
            "DEFAULT_NOTE_BUDGET",
            "DEFAULT_POTENTIAL_BUDGET",
            "DEFAULT_UNIVERSAL_OBJECTIVE",
            "EVENTS_ALLOWING_SKIP",
            "EVENTS_ALLOWING_SKIP_BITMASK",
            "EVENTS_MANDATORY_CHOICE",
            "EXPECTED_ABI_VERSION",
            "EXPORT_FORMAT_VERSION",
            "F20ExactResult",
            "LIVE_EVENT_SPECS",
            "LiveEventSpec",
            "MAX_MODIFIED_NOTE_COUNT",
            "MAX_POTENTIAL_LEVEL",
            "MELODY_TO_NOTE_ID",
            "MaaNativeSearcher",
            "MaaNoteRules",
            "ModifierBudget",
            "NOTE_IDS",
            "NOTE_ID_TO_MELODY",
            "NOTE_INDEX",
            "NOTE_NAMES_CN",
            "NOTE_NAMES_CN_DETAIL",
            "NativeBatchSim",
            "NativeNNModel",
            "NativeTinyNNModel",
            "NoteModifyResult",
            "NumpyConditionedJointPolicy",
            "OnlineSearchConfig",
            "PostRunPlan",
            "PotentialItem",
            "PotentialModifyResult",
            "PublicStateSnapshot",
            "SEARCH_PRESETS",
            "SearchDecision",
            "TINY_ARCH_VERSION",
            "TINY_EXPORT_FORMAT",
            "TOWER_ELEMENT_NOTE_IDS",
            "TieredObjectiveConfig",
            "align_joint_to_pure_indices",
            "build_postrun_plan",
            "build_postrun_plan_from_tracker",
            "build_shop_goods",
            "concerto_tables_from_maa_discs",
            "count_tiny_params",
            "encode_joint_menu",
            "encode_pure_actions",
            "event_allows_skip",
            "export_tiny_to_npz",
            "extract_concerto_tables",
            "extract_disc_ids",
            "extract_labeled_items_from_tracker",
            "filter_live_event_actions",
            "format_postrun_plan",
            "get_default_note_rules",
            "is_native_sim_available",
            "items_from_state",
            "load_joint_config",
            "make_joint_state_view",
            "make_search_preset",
            "native_nn_cpu_caps",
            "optimize_notes_with_melody",
            "optimize_potentials_with_brew",
            "parse_note_counts",
            "reload_native_sim_lib",
            "resolve_checkpoint_path",
            "resolve_online_search_config",
            "resolve_tiny_rollout_path",
            "solve_f20_exact",
        ]
        '''
    )


def _render_staged_config_json() -> str:
    raw = json.loads((PROJECT_ROOT / "maa_dropin" / "joint_config.json").read_text(encoding="utf-8-sig"))

    def _to_models_rel(val: Any) -> Any:
        if isinstance(val, str) and val.endswith(".npz"):
            return f"models/{Path(val).name}"
        return val

    ckpts = raw.get("checkpoints")
    if isinstance(ckpts, dict):
        raw["checkpoints"] = {k: _to_models_rel(v) for k, v in ckpts.items()}
    if "tiny_rollout_npz" in raw:
        raw["tiny_rollout_npz"] = _to_models_rel(raw["tiny_rollout_npz"])
    tiny_ckpts = raw.get("tiny_rollout_checkpoints")
    if isinstance(tiny_ckpts, dict):
        raw["tiny_rollout_checkpoints"] = {k: _to_models_rel(v) for k, v in tiny_ckpts.items()}
    os_cfg = raw.get("online_search")
    if isinstance(os_cfg, dict):
        if "tiny_rollout_npz" in os_cfg:
            os_cfg["tiny_rollout_npz"] = _to_models_rel(os_cfg["tiny_rollout_npz"])
        prof_ovrs = os_cfg.get("profile_overrides")
        if isinstance(prof_ovrs, dict):
            for _pk, pv in prof_ovrs.items():
                if isinstance(pv, dict) and "tiny_rollout_npz" in pv:
                    pv["tiny_rollout_npz"] = _to_models_rel(pv["tiny_rollout_npz"])
    return json.dumps(raw, ensure_ascii=False, indent=4) + "\n"


# ============================================================================
# 2. Pure-NumPy Synthetic v4 (172/88 Dual-Stage) & 0.55M Tiny-Net Builders
# ============================================================================

def make_synthetic_v4_dual_stage_npz(
    out_path: str | Path,
    *,
    seed: int = 20260401,
    width: int = 64,
    state_blocks: int = 1,
    action_blocks: int = 1,
    cond_state_dim: int = 172,
    cond_action_dim: int = 88,
    stage_gate_dim: int = 64,
    source_pure_npz: str | Path | None = None,
) -> dict[str, Any]:
    """零 torch 纯 NumPy 生成合法 v4 `172/88` 双阶段门控 `.npz`（供冒烟与单测使用）。"""
    rng = np.random.default_rng(seed)

    def _w(shape: tuple[int, ...], scale: float = 0.04) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def _b(d: int, scale: float = 0.02) -> np.ndarray:
        return (rng.standard_normal((d,)) * scale).astype(np.float32)

    arrays: dict[str, np.ndarray] = {}
    if source_pure_npz is not None and Path(source_pure_npz).is_file():
        with np.load(source_pure_npz, allow_pickle=False) as src:
            for k in src.files:
                if k.startswith("pure_core.") or k.startswith("tail_action."):
                    arrays[k] = np.ascontiguousarray(src[k])
    else:
        cp = "pure_core.structured_core.weights."
        core_shapes = (
            ("role_0", (140, 256)),
            ("role_1", (256, 256)),
            ("global_0", (310, 512)),
            ("global_1", (512, 256)),
            ("context_0", (1754, 1024)),
            ("context_1", (1024, 512)),
            ("residual_0_0", (512, 1024)),
            ("residual_0_1", (1024, 512)),
            ("root_projection", (1242, 384)),
            ("offset_0", (1242, 128)),
            ("offset_1", (128, 1)),
            ("action_projection", (754, 384)),
            ("action_0", (384, 256)),
            ("action_1", (256, 128)),
            ("action_2", (128, 1)),
        )
        for name, (in_d, out_d) in core_shapes:
            arrays[f"{cp}{name}_W"] = _w((in_d, out_d), 0.02)
            arrays[f"{cp}{name}_b"] = _b(out_d, 0.01)
        arrays[f"{cp}residual_gamma"] = np.ones((512,), dtype=np.float32)
        arrays["tail_action.max_coins_value"] = np.array([300], dtype=np.int64)
        arrays["tail_action.hidden.weight"] = _w((64, 1249), 0.02)
        arrays["tail_action.hidden.bias"] = _b(64, 0.01)
        arrays["tail_action.out.weight"] = _w((1, 64), 0.02)
        arrays["tail_action.out.bias"] = _b(1, 0.01)

    pure_root_dim = int(arrays["pure_core.structured_core.weights.root_projection_W"].shape[1])
    pure_action_dim = int(arrays["pure_core.structured_core.weights.action_2_W"].shape[0])
    head_hid = width // 2

    arrays["root_in.0.weight"] = _w((width, pure_root_dim + cond_state_dim), 0.04)
    arrays["root_in.0.bias"] = _b(width)
    arrays["root_in.2.weight"] = _w((width, width), 0.04)
    arrays["root_in.2.bias"] = _b(width)
    for i in range(state_blocks):
        arrays[f"root_blocks.{i}.norm.weight"] = np.ones((width,), dtype=np.float32)
        arrays[f"root_blocks.{i}.norm.bias"] = np.zeros((width,), dtype=np.float32)
        arrays[f"root_blocks.{i}.film.weight"] = _w((width * 2, 4), 0.05)
        arrays[f"root_blocks.{i}.film.bias"] = _b(width * 2)
        arrays[f"root_blocks.{i}.fc1.weight"] = _w((width * 2, width), 0.04)
        arrays[f"root_blocks.{i}.fc1.bias"] = _b(width * 2)
        arrays[f"root_blocks.{i}.fc2.weight"] = _w((width, width * 2), 0.04)
        arrays[f"root_blocks.{i}.fc2.bias"] = _b(width)
    arrays["root_norm.weight"] = np.ones((width,), dtype=np.float32)
    arrays["root_norm.bias"] = np.zeros((width,), dtype=np.float32)

    act_in_dim = width + pure_action_dim + 2 + cond_action_dim
    arrays["action_in.0.weight"] = _w((width, act_in_dim), 0.04)
    arrays["action_in.0.bias"] = _b(width)
    arrays["action_in.2.weight"] = _w((width, width), 0.04)
    arrays["action_in.2.bias"] = _b(width)
    for i in range(action_blocks):
        arrays[f"action_blocks.{i}.norm.weight"] = np.ones((width,), dtype=np.float32)
        arrays[f"action_blocks.{i}.norm.bias"] = np.zeros((width,), dtype=np.float32)
        arrays[f"action_blocks.{i}.film.weight"] = _w((width * 2, 4), 0.05)
        arrays[f"action_blocks.{i}.film.bias"] = _b(width * 2)
        arrays[f"action_blocks.{i}.fc1.weight"] = _w((width * 2, width), 0.04)
        arrays[f"action_blocks.{i}.fc1.bias"] = _b(width * 2)
        arrays[f"action_blocks.{i}.fc2.weight"] = _w((width, width * 2), 0.04)
        arrays[f"action_blocks.{i}.fc2.bias"] = _b(width)
    arrays["action_norm.weight"] = np.ones((width,), dtype=np.float32)
    arrays["action_norm.bias"] = np.zeros((width,), dtype=np.float32)

    arrays["state_val_head.0.weight"] = _w((head_hid, width), 0.04)
    arrays["state_val_head.0.bias"] = _b(head_hid)
    arrays["state_val_head.2.weight"] = _w((1, head_hid), 0.04)
    arrays["state_val_head.2.bias"] = np.array([150.0], dtype=np.float32)
    arrays["q_head_hidden.weight"] = _w((head_hid, width), 0.04)
    arrays["q_head_hidden.bias"] = _b(head_hid)
    arrays["q_head_out.weight"] = _w((1, head_hid), 0.04)
    arrays["q_head_out.bias"] = _b(1)
    arrays["state_prob_head.0.weight"] = _w((head_hid, width), 0.04)
    arrays["state_prob_head.0.bias"] = _b(head_hid)
    arrays["state_prob_head.2.weight"] = _w((3, head_hid), 0.04)
    arrays["state_prob_head.2.bias"] = np.array([-0.2, 0.1, 0.3], dtype=np.float32)
    arrays["action_prob_head.0.weight"] = _w((head_hid, width), 0.04)
    arrays["action_prob_head.0.bias"] = _b(head_hid)
    arrays["action_prob_head.2.weight"] = _w((3, head_hid), 0.04)
    arrays["action_prob_head.2.bias"] = np.array([-0.1, 0.1, 0.2], dtype=np.float32)

    # v4 dual-stage gated head
    arrays["stage_gate.0.weight"] = _w((stage_gate_dim, width), 0.05)
    arrays["stage_gate.0.bias"] = _b(stage_gate_dim)
    arrays["stage_gate.2.weight"] = _w((1, stage_gate_dim), 0.05)
    arrays["stage_gate.2.bias"] = _b(1)
    arrays["early_head_hidden.weight"] = _w((head_hid, width), 0.04)
    arrays["early_head_hidden.bias"] = _b(head_hid)
    arrays["early_head_out.weight"] = _w((1, head_hid), 0.03)
    arrays["early_head_out.bias"] = _b(1)
    arrays["late_head_hidden.weight"] = _w((head_hid, width), 0.04)
    arrays["late_head_hidden.bias"] = _b(head_hid)
    arrays["late_head_out.weight"] = _w((1, head_hid), 0.03)
    arrays["late_head_out.bias"] = _b(1)
    arrays["prior_scale"] = np.array([2.0], dtype=np.float32)

    meta = {
        "export_format": "stella_cond_joint_numpy_v2",
        "model_id": "synthetic_v4_dual_stage_smoke",
        "architecture": "stella_cond_joint_grad_v4_dueling_dualstage",
        "model_kwargs": {
            "width": int(width),
            "state_blocks": int(state_blocks),
            "action_blocks": int(action_blocks),
            "dual_stage_head": True,
        },
        "cond_state_dim": int(cond_state_dim),
        "cond_action_dim": int(cond_action_dim),
        "dual_stage_head": True,
    }
    arrays["__metadata__"] = np.asarray(json.dumps(meta, ensure_ascii=False))
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        np.savez(f, **arrays)
    meta["npz_sha256"] = _sha256_file(p)
    meta["npz_bytes"] = int(p.stat().st_size)
    return meta


def make_synthetic_tiny_npz(
    out_path: str | Path,
    *,
    seed: int = 20260402,
    cond_state_dim: int = 172,
    cond_action_dim: int = 88,
    root_dim: int = 192,
    root_hidden: int = 256,
    root_blocks: int = 2,
    act_dim: int = 160,
    act_hidden: int = 256,
    act_blocks: int = 1,
    has_aux_head: bool = True,
    aux_hidden: int = 64,
) -> dict[str, Any]:
    """零 torch 纯 NumPy 生成完整 0.55M Rollout Tiny-Net `.npz`（供冒烟与单测使用）。"""
    from stellalab.tiny_rollout import PURE_ACTION_DIM, PURE_STATE_DIM, export_tiny_to_npz

    rng = np.random.default_rng(seed)

    def _w(out_d: int, in_d: int, scale: float = 0.05) -> np.ndarray:
        return (rng.standard_normal((out_d, in_d)) * scale).astype(np.float32)

    def _b(d: int, scale: float = 0.03) -> np.ndarray:
        return (rng.standard_normal((d,)) * scale).astype(np.float32)

    params: dict[str, np.ndarray] = {
        "root_in.weight": _w(root_dim, PURE_STATE_DIM + cond_state_dim, 0.03),
        "root_in.bias": _b(root_dim),
    }
    for i in range(root_blocks):
        params[f"root_blocks.{i}.norm.weight"] = (1.0 + _b(root_dim, 0.05)).astype(np.float32)
        params[f"root_blocks.{i}.norm.bias"] = _b(root_dim, 0.02)
        params[f"root_blocks.{i}.film.weight"] = _w(root_dim * 2, 4, 0.08)
        params[f"root_blocks.{i}.film.bias"] = _b(root_dim * 2, 0.02)
        params[f"root_blocks.{i}.fc1.weight"] = _w(root_hidden, root_dim, 0.05)
        params[f"root_blocks.{i}.fc1.bias"] = _b(root_hidden)
        params[f"root_blocks.{i}.fc2.weight"] = _w(root_dim, root_hidden, 0.05)
        params[f"root_blocks.{i}.fc2.bias"] = _b(root_dim)
    params["root_norm.weight"] = (1.0 + _b(root_dim, 0.05)).astype(np.float32)
    params["root_norm.bias"] = _b(root_dim, 0.02)

    params["act_in.weight"] = _w(act_dim, root_dim + PURE_ACTION_DIM + 1 + cond_action_dim, 0.04)
    params["act_in.bias"] = _b(act_dim)
    for i in range(act_blocks):
        params[f"act_blocks.{i}.norm.weight"] = (1.0 + _b(act_dim, 0.05)).astype(np.float32)
        params[f"act_blocks.{i}.norm.bias"] = _b(act_dim, 0.02)
        params[f"act_blocks.{i}.film.weight"] = _w(act_dim * 2, 4, 0.08)
        params[f"act_blocks.{i}.film.bias"] = _b(act_dim * 2, 0.02)
        params[f"act_blocks.{i}.fc1.weight"] = _w(act_hidden, act_dim, 0.05)
        params[f"act_blocks.{i}.fc1.bias"] = _b(act_hidden)
        params[f"act_blocks.{i}.fc2.weight"] = _w(act_dim, act_hidden, 0.05)
        params[f"act_blocks.{i}.fc2.bias"] = _b(act_dim)
    params["act_norm.weight"] = (1.0 + _b(act_dim, 0.05)).astype(np.float32)
    params["act_norm.bias"] = _b(act_dim, 0.02)
    params["q_out.weight"] = _w(1, act_dim, 0.05)
    params["q_out.bias"] = _b(1, 0.02)

    if has_aux_head:
        params["aux_head.0.weight"] = _w(aux_hidden, root_dim, 0.05)
        params["aux_head.0.bias"] = _b(aux_hidden)
        params["aux_head.2.weight"] = _w(4, aux_hidden, 0.05)
        params["aux_head.2.bias"] = np.array([150.0, 0.0, 0.1, 0.2], dtype=np.float32)

    return export_tiny_to_npz(params, out_path, model_id="synthetic_tiny_rollout_v4_smoke")


# ============================================================================
# 3. Staging Builder, Hygiene Auditor, Standalone Smoke & Optional Live Apply
# ============================================================================

def audit_staged_joint_engine(
    staging_dir: str | Path,
    *,
    expect_dll: bool = True,
) -> dict[str, Any]:
    """对暂存 `joint_engine/` 执行全量静态禁用词、AST 导入与语法编译审计。"""
    sdir = Path(staging_dir)
    if not sdir.is_dir():
        raise FileNotFoundError(f"Staging directory does not exist: {sdir}")

    missing_files = [fn for fn in REQUIRED_STAGED_FILES if not (sdir / fn).is_file()]
    lib_name = "stella_sim_native.dll" if platform.system() == "Windows" else "libstella_sim_native.so"
    dll_present = (sdir / lib_name).is_file()
    if expect_dll and not dll_present:
        missing_files.append(lib_name)

    forbidden_hits: list[dict[str, Any]] = []
    ast_violations: list[dict[str, Any]] = []
    syntax_errors: list[dict[str, Any]] = []
    file_hashes: dict[str, dict[str, Any]] = {}

    for path in sorted(sdir.iterdir()):
        if not path.is_file():
            continue
        file_hashes[path.name] = {
            "bytes": int(path.stat().st_size),
            "sha256": _sha256_file(path),
        }
        if path.suffix not in (".py", ".json"):
            continue
        content = path.read_text(encoding="utf-8")
        low = content.lower()
        for tok in FORBIDDEN_SUBSTRINGS:
            if tok.lower() in low:
                # 定位行号便于审计排障
                hit_lines = [
                    ln for ln, line in enumerate(content.splitlines(), 1) if tok.lower() in line.lower()
                ]
                forbidden_hits.append({"file": path.name, "token": tok, "lines": hit_lines[:5]})
        if FORBIDDEN_LOCAL_PATH_RE.search(content):
            hit_lines = [
                ln for ln, line in enumerate(content.splitlines(), 1) if FORBIDDEN_LOCAL_PATH_RE.search(line)
            ]
            forbidden_hits.append({"file": path.name, "token": "<local_abs_path>", "lines": hit_lines[:5]})
        if path.suffix == ".py":
            try:
                tree = ast.parse(content, filename=str(path))
                compile(tree, str(path), "exec")
            except SyntaxError as exc:
                syntax_errors.append({"file": path.name, "error": str(exc)})
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".", 1)[0]
                        if root in FORBIDDEN_IMPORT_ROOTS:
                            ast_violations.append({"file": path.name, "line": node.lineno, "import": alias.name})
                elif isinstance(node, ast.ImportFrom):
                    if node.level == 0 and node.module:
                        root = node.module.split(".", 1)[0]
                        if root in FORBIDDEN_IMPORT_ROOTS:
                            ast_violations.append({"file": path.name, "line": node.lineno, "import": node.module})

    ok = (not missing_files) and (not forbidden_hits) and (not ast_violations) and (not syntax_errors)
    return {
        "ok": ok,
        "staging_dir": str(sdir.resolve()),
        "dll_present": dll_present,
        "missing_files": missing_files,
        "forbidden_hits": forbidden_hits,
        "ast_violations": ast_violations,
        "syntax_errors": syntax_errors,
        "file_hashes": file_hashes,
    }


def run_standalone_smoke_check(
    staging_dir: str | Path,
    *,
    python_exe: str | Path | None = None,
    main_npz: str | Path | None = None,
    tiny_npz: str | Path | None = None,
    maa_base_plugin_root: str | Path = UPSTREAM_MAA_PLUGIN_ROOT,
) -> dict[str, Any]:
    """在剥离项目根目录与 `torch` 的嵌入式独立 Python 子进程中端到端冒烟暂存 `joint_engine/`。"""
    sdir = Path(staging_dir).resolve()
    base_root = Path(maa_base_plugin_root).resolve()
    py = str(python_exe or sys.executable)

    for req in ("critic", "deployment_preset.py"):
        if not (base_root / req).exists():
            raise FileNotFoundError(f"Missing Maa base asset {req!r} under {base_root}")
    note_rules_src = base_root / "data" / "note_rules.json"
    if not note_rules_src.is_file():
        note_rules_src = maa_data_file("note_rules.json")
    if not note_rules_src.is_file():
        raise FileNotFoundError(f"Missing Maa note_rules.json under {base_root} or bundled data/")

    with tempfile.TemporaryDirectory(prefix="stella_maa_smoke_") as tmp_str:
        tmp_dir = Path(tmp_str)
        pkg_root = tmp_dir / "climb_tower_neural"
        pkg_root.mkdir(parents=True, exist_ok=True)
        _write_utf8(pkg_root / "__init__.py", "")
        shutil.copytree(base_root / "critic", pkg_root / "critic")
        shutil.copy2(base_root / "deployment_preset.py", pkg_root / "deployment_preset.py")
        (pkg_root / "data").mkdir(parents=True, exist_ok=True)
        shutil.copy2(note_rules_src, pkg_root / "data" / "note_rules.json")
        shutil.copytree(sdir, pkg_root / "joint_engine")

        # 准备 v4 (172/88 dual-stage) 与 0.55M Tiny-Net 测试权重（优先用户传入，否则纯 NumPy 合成）
        if main_npz is not None and Path(main_npz).is_file():
            eff_main = Path(main_npz).resolve()
            main_is_synth = False
        else:
            eff_main = tmp_dir / "synth_v4_dual_stage.npz"
            make_synthetic_v4_dual_stage_npz(eff_main)
            main_is_synth = True

        if tiny_npz is not None and Path(tiny_npz).is_file():
            eff_tiny = Path(tiny_npz).resolve()
            tiny_is_synth = False
        else:
            eff_tiny = tmp_dir / "synth_tiny_055m.npz"
            make_synthetic_tiny_npz(eff_tiny)
            tiny_is_synth = True

        smoke_script = tmp_dir / "_run_smoke.py"
        smoke_code = textwrap.dedent(
            f"""\
            import json
            import sys
            from dataclasses import replace
            from pathlib import Path

            import numpy as np

            # 严格模拟嵌入式 MaaStellaSora Python：绝不把项目根加入 sys.path
            sys.path = [p for p in sys.path if "stella-tower-lab" not in p.lower()]
            sys.path.insert(0, {str(tmp_dir)!r})

            from climb_tower_neural.critic.environment import Action, legal_actions, sim
            from climb_tower_neural.deployment_preset import DeploymentPreset
            import climb_tower_neural.joint_engine as je
            from climb_tower_neural.joint_engine import (
                BatchedTinyRolloutPolicy,
                MaaNativeSearcher,
                ModifierBudget,
                NumpyConditionedJointPolicy,
                PublicStateSnapshot,
                SEARCH_PRESETS,
                build_postrun_plan,
                encode_joint_menu,
                filter_live_event_actions,
                format_postrun_plan,
                get_default_note_rules,
                is_native_sim_available,
                items_from_state,
                load_joint_config,
                make_joint_state_view,
                make_search_preset,
                reload_native_sim_lib,
                solve_f20_exact,
            )

            # 1. 校验 config.json 与 6 档预设完整性
            cfg = load_joint_config(Path({str(pkg_root)!r}))
            for prof in ("universal", "light_dust_special", "universal_v1", "light_dust_special_v1", "universal_v4", "light_dust_v4"):
                assert prof in cfg["checkpoints"], f"Missing profile {{prof}}"
                assert cfg["checkpoints"][prof].startswith("models/"), f"Non-portable path: {{cfg['checkpoints'][prof]}}"
            assert cfg.get("tiny_rollout_npz", "").startswith("models/")
            for pname in (
                "f18_20_hybrid_500ms",
                "f19_20_hybrid_500ms",
                "afk_f19_20_2000ms",
                "v4_tiny_500ms",
                "v4_tiny_2ply_500ms",
                "v4_tiny_2ply_afk_2000ms",
            ):
                assert pname in SEARCH_PRESETS
                pc = make_search_preset(pname, num_threads=2)
                assert pc.allow_timeout_override is False
            assert make_search_preset("v4_tiny_500ms").use_f20_exact is True
            assert make_search_preset("v4_tiny_2ply_500ms").two_ply_enabled is True
            assert make_search_preset("afk_f19_20_2000ms").budget_ms == 2000.0

            # 2. 校验 172/88 特征维度与 v4 双阶段头推理 + 0.55M Tiny-Net 推理
            rules = get_default_note_rules(str(Path({str(pkg_root)!r}) / "data" / "note_rules.json"))
            pools = (
                (6, 6, 0),
                (6, 6, 6, 6, 6, 2, 0, 0, 0),
                (6, 4, 0),
                (6, 0, 0, 0, 0, 0, 0, 0, 0),
                (6, 0, 0),
                (1, 2, 0, 0, 0, 0, 0, 0, 0),
            )
            preset = DeploymentPreset("light_dust_smoke", pools)
            base_core = sim.initial_from_pools(pools)
            f20_shop = replace(
                base_core,
                phase="SHOP",
                floor=20,
                node=46,
                shopOrdinal=4,
                shopReturnPhase="ADVANCE",
                coins=120,
                restocks=0,
                freeEnhance=True,
                paidIndex=0,
                source=None,
                offer=(),
                H=((1, 1, 6, 5, 2), (1, 2, 6, 5, 4), (2, 1, 6, 5, 1), (3, 1, 6, 6, 1), (2, 2, 0, 4, 1)),
                pools=((0,), (6, 2, 0, 0, 0), (4, 0), (6, 0, 0, 0, 0, 0, 0, 0), (0, 0), (1, 2, 0, 0, 0, 0, 0, 0, 0)),
            )
            visible_items = [
                {{"slot": 1, "internal_name": "melody_of_lux", "quantity": 5, "price": 72, "bought": False, "trekker_specified": False}},
                {{"slot": 2, "internal_name": "melody_of_skill", "quantity": 5, "price": 90, "bought": False, "trekker_specified": False}},
            ]
            acts = (
                Action("ENHANCE", 0, 0, 0, ""),
                Action("BUY_NOTE", 1, 72, 90022, "shop_note_slot_1"),
                Action("BUY_NOTE", 2, 90, 90016, "shop_note_slot_2"),
                Action("LEAVE", 0, 0, 0, ""),
            )
            note_ctx = {{
                "counts": {{"melody_of_pummel": 12, "melody_of_luck": 15, "melody_of_stamina": 15, "melody_of_skill": 12, "melody_of_lux": 10}},
                "main_discs": [214066, 214067, 214038],
                "tower": "光土",
                "lead_element": 5,
            }}

            jview = make_joint_state_view(f20_shop, note_context=note_ctx, visible_items=visible_items, rules=rules)
            feat = encode_joint_menu(jview, acts, rules, ModifierBudget(5, 15), preset=preset)
            assert feat["cond_state"].shape == (172,), feat["cond_state"].shape
            assert feat["cond_actions"].shape == (len(acts), 88), feat["cond_actions"].shape

            policy = NumpyConditionedJointPolicy.load(Path({str(eff_main)!r}))
            pred = policy.score_maa(f20_shop, acts, preset=preset, note_context=note_ctx, visible_items=visible_items, rules=rules)
            assert pred["q"].shape == (len(acts),) and bool(np.all(np.isfinite(pred["q"])))
            assert pred["state_probs"].shape == (3,) and bool(np.all((pred["state_probs"] >= 0.0) & (pred["state_probs"] <= 1.0)))

            tiny_pol = BatchedTinyRolloutPolicy.load(Path({str(eff_tiny)!r}))
            tiny_pred = tiny_pol.predict_encoded(feat)
            assert tiny_pred["q"].shape == (len(acts),) and bool(np.all(np.isfinite(tiny_pred["q"])))

            # 3. 校验 event_parity 与 f20_exact 零泄漏独立求解
            ev_core = replace(base_core, phase="EVENT", eventId=101)
            ev_acts = (Action("EVENT_OPTION", 10101, 0, 0, ""), Action("SKIP_EVENT", 0, 0, 0, ""))
            filtered = filter_live_event_actions(ev_core, ev_acts, strict_live_events=True)
            assert len(filtered) == 1 and filtered[0].kind == "EVENT_OPTION"

            snap_f20 = PublicStateSnapshot.from_maa_state(
                f20_shop, original_pools=pools, note_context=note_ctx, visible_items=visible_items, rules=rules
            )
            assert snap_f20.core.shopReturnPhase == "END"
            ex_res = solve_f20_exact(snap_f20, acts, rules, ModifierBudget(5, 15))
            assert ex_res.solved is True and 0 <= ex_res.best_action_index < len(acts)
            ex_no_note = solve_f20_exact(snap_f20, (acts[0], acts[3]), rules, ModifierBudget(5, 15), allow_buy_note=False)
            assert ex_no_note.solved is True
            ex_no_note_blocked = solve_f20_exact(snap_f20, acts, rules, ModifierBudget(5, 15), allow_buy_note=False)
            assert ex_no_note_blocked.solved is False and ex_no_note_blocked.reason == "buy_note_disabled"

            # 3b. 商店饮品/强化奖励页货架快照保留（BUY -> PAGE (returnPhase="SHOP") -> SHOP）
            shop_page_core = replace(
                f20_shop,
                phase="PAGE",
                source=sim.Source("regular", "any", 0, "SHOP"),
                offer=((1, 1, 6, 0, 1, 2001, 0), (1, 2, 0, 0, 0, 2002, 0), (1, 2, 0, 0, 0, 2003, 0)),
            )
            jview_sp = make_joint_state_view(shop_page_core, note_context=note_ctx, visible_items=visible_items, rules=rules)
            snap_sp = PublicStateSnapshot.from_maa_state(
                shop_page_core, original_pools=pools, note_context=note_ctx, visible_items=visible_items, rules=rules
            )
            assert len(jview_sp.goods) == len(visible_items) and len(snap_sp.full_stock) == len(visible_items)

            # 4. 校验在线搜索（使用真实推进到 F19 PAGE 的合法态测试 v4_tiny_500ms + v4_tiny_2ply_500ms；并强制测试缺失 DLL fail-open！）
            from random import Random
            native_avail_initial = bool(is_native_sim_available())
            rng_s = Random(202697001)
            tr0 = sim.advance_to_decision(sim.initial_from_pools(pools), rng_s)
            cur_s, lat_s = tr0.state, tr0.latent
            f19_page = None
            page_acts = ()
            while cur_s.phase != "END":
                la = legal_actions(cur_s)
                if cur_s.floor >= 19 and cur_s.phase == "PAGE" and len(la) >= 2:
                    f19_page = cur_s
                    page_acts = la
                    break
                tr = sim.step(cur_s, la[0], rng_s, lat_s)
                cur_s, lat_s = tr.state, tr.latent
            assert f19_page is not None and len(page_acts) >= 2

            search_1ply_ok = False
            search_2ply_ok = False
            if native_avail_initial:
                cfg_1ply = make_search_preset("v4_tiny_500ms", budget_ms=1500.0, num_threads=2)
                cfg_1ply = replace(cfg_1ply, trigger=replace(cfg_1ply.trigger, max_q_gap=None, max_q_gap_by_phase=None))
                s1 = MaaNativeSearcher(policy, cfg_1ply, rollout_tiny_policy=tiny_pol)
                try:
                    d1 = s1.decide_maa(f19_page, page_acts, preset=preset, note_context=note_ctx, rules=rules)
                    assert 0 <= d1.action_index < len(page_acts)
                    assert d1.search_triggered is True
                    assert d1.actual_backend == "native_tiny", d1.actual_backend
                    assert d1.rollout_steps > 0, d1.rollout_steps
                    search_1ply_ok = True
                finally:
                    s1.close()

                cfg_2ply = make_search_preset("v4_tiny_2ply_500ms", budget_ms=1500.0, num_threads=2)
                cfg_2ply = replace(cfg_2ply, trigger=replace(cfg_2ply.trigger, max_q_gap=None, max_q_gap_by_phase=None))
                s2 = MaaNativeSearcher(policy, cfg_2ply, rollout_tiny_policy=tiny_pol)
                try:
                    d2 = s2.decide_maa(f19_page, page_acts, preset=preset, note_context=note_ctx, rules=rules)
                    assert 0 <= d2.action_index < len(page_acts)
                    assert d2.search_triggered is True
                    assert d2.actual_backend == "native_tiny_2ply", d2.actual_backend
                    assert d2.rollout_steps > 0, d2.rollout_steps
                    search_2ply_ok = True
                finally:
                    s2.close()

            # 强制模拟缺失 DLL -> 验证无异常 fail-open 回退纯 NumPy 贪心！
            assert reload_native_sim_lib(Path({str(tmp_dir / "nonexistent_missing.dll")!r})) is False
            assert is_native_sim_available() is False
            cfg_fo = make_search_preset("v4_tiny_500ms", num_threads=2, use_f20_exact=False)
            cfg_fo = replace(cfg_fo, trigger=replace(cfg_fo.trigger, max_q_gap=None, max_q_gap_by_phase=None))
            s_fo = MaaNativeSearcher(policy, cfg_fo, rollout_tiny_policy=tiny_pol)
            try:
                d_fo = s_fo.decide_maa(f19_page, page_acts, preset=preset, note_context=note_ctx, rules=rules)
                assert d_fo.search_triggered is False
                assert d_fo.override_applied is False
                assert d_fo.trigger_reason == "native_unavailable_fallback"
                assert d_fo.actual_backend == "base_policy"
                assert d_fo.action_index == d_fo.base_action_index
                d_unk = s_fo.decide_maa(
                    f19_page,
                    page_acts,
                    preset=preset,
                    note_context=dict(note_ctx, main_discs=[214066, 214067]),
                    rules=rules,
                )
                assert d_unk.concerto_status == "unknown"
                assert d_unk.actual_backend == "pure_potential_fallback"
                assert d_unk.search_triggered is False
            finally:
                s_fo.close()

            # 5. 校验终局修补顾问（含缺失主秘纹退回 unknown 与纯潜能）
            plan = build_postrun_plan(
                items_from_state(f20_shop.H, f20_shop.pools),
                snap_f20.notes,
                [214066, 214067, 214038],
                pot_budget=5,
                note_budget=15,
                rules_path=str(Path({str(pkg_root)!r}) / "data" / "note_rules.json"),
            )
            assert plan.concerto_status == "known"
            txt = format_postrun_plan(plan)
            assert "星塔终局修补建议" in txt
            plan_unk = build_postrun_plan(
                items_from_state(f20_shop.H, f20_shop.pools),
                snap_f20.notes,
                [214066, 214067],
                pot_budget=5,
                note_budget=15,
                rules_path=str(Path({str(pkg_root)!r}) / "data" / "note_rules.json"),
            )
            assert plan_unk.concerto_status == "unknown"
            assert plan_unk.graduated_before is False and plan_unk.graduated_after is False
            assert plan_unk.melody.notes_moved == 0 and plan_unk.melody.all_lv1_after is False
            txt_unk = format_postrun_plan(plan_unk)
            assert "unknown" in txt_unk

            # 6. 终极零污染断言
            assert "torch" not in sys.modules, "torch leaked into sys.modules!"
            assert "stellalab" not in sys.modules, "stellalab leaked into sys.modules!"
            assert "integrated_r3" not in sys.modules, "integrated_r3 leaked into sys.modules!"

            print(json.dumps({{
                "smoke_ok": True,
                "dual_stage_head": bool(policy.dual_stage_head),
                "policy_dims": [int(policy.cond_state_dim), int(policy.cond_action_dim)],
                "tiny_param_count": int(tiny_pol.param_count),
                "f20_exact_solved": bool(ex_res.solved),
                "native_available": native_avail_initial,
                "search_1ply_ok": search_1ply_ok,
                "search_2ply_ok": search_2ply_ok,
                "fail_open_ok": True,
                "torch_in_modules": "torch" in sys.modules,
            }}, ensure_ascii=False))
            """
        )
        _write_utf8(smoke_script, smoke_code)

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.pop("PYTHONPATH", None)

        proc = subprocess.run(
            [py, str(smoke_script)],
            cwd=str(tmp_dir),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Standalone staging smoke check failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        last_line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
        res = json.loads(last_line)
        res["python_exe"] = py
        res["main_npz_synthetic"] = main_is_synth
        res["tiny_npz_synthetic"] = tiny_is_synth
        return res


def stage_joint_engine(
    staging_dir: str | Path = DEFAULT_STAGING_DIR,
    *,
    include_dll: bool = True,
    dll_path: str | Path | None = None,
    run_smoke: bool = True,
    python_exe: str | Path | None = None,
    main_npz: str | Path | None = None,
    tiny_npz: str | Path | None = None,
    apply_to_live: bool = False,
    live_plugin_root: str | Path | None = DEFAULT_LIVE_PLUGIN_ROOT,
    no_inline_backup: bool = False,
) -> dict[str, Any]:
    """生成自包含 v4 `joint_engine/` 暂存包，执行全量静态审计与独立冒烟；默认绝不触碰实机目录。"""
    sdir = Path(staging_dir)
    if sdir.exists():
        shutil.rmtree(sdir)
    sdir.mkdir(parents=True, exist_ok=True)

    rendered_files: dict[str, str] = {
        "modifiers.py": _render_modifiers_py(),
        "objectives.py": _render_objectives_py(),
        "event_parity.py": _render_event_parity_py(),
        "f20_exact.py": _render_f20_exact_py(),
        "tiny_rollout.py": _render_tiny_rollout_py(),
        "features.py": _render_features_py(),
        "policy.py": _render_policy_py(),
        "native_sim.py": _render_native_sim_py(),
        "online_search.py": _render_online_search_py(),
        "advisor.py": _render_advisor_py(),
        "__init__.py": _render_init_py(),
        "config.json": _render_staged_config_json(),
    }
    for fname, content in rendered_files.items():
        _write_utf8(sdir / fname, content)

    dll_copied = False
    if include_dll:
        lib_name = "stella_sim_native.dll" if platform.system() == "Windows" else "libstella_sim_native.so"
        src_dll = Path(dll_path) if dll_path is not None else (PROJECT_ROOT / "stellalab" / "csrc" / lib_name)
        if not src_dll.is_file():
            raise FileNotFoundError(
                f"Compiled native library not found at {src_dll}; build it first or pass --skip-dll"
            )
        shutil.copy2(src_dll, sdir / src_dll.name)
        dll_copied = True

    audit = audit_staged_joint_engine(sdir, expect_dll=include_dll)
    if not audit["ok"]:
        raise RuntimeError(f"Staged joint_engine hygiene audit FAILED: {json.dumps(audit, ensure_ascii=False, indent=2)}")

    smoke = None
    if run_smoke:
        smoke = run_standalone_smoke_check(
            sdir,
            python_exe=python_exe,
            main_npz=main_npz,
            tiny_npz=tiny_npz,
        )

    applied_info = None
    if apply_to_live:
        if live_plugin_root is None:
            raise ValueError("--apply-to-live requires --live-plugin-root or MAA_STELLA_SORA_ROOT env var")
        live_root = Path(live_plugin_root)
        if not live_root.is_dir():
            raise FileNotFoundError(f"Live plugin root not found: {live_root}")
        target = live_root / "joint_engine"
        backup_dir = None
        if target.exists():
            if not no_inline_backup:
                backup_dir = live_root / f"joint_engine.bak.{int(os.path.getmtime(target))}"
                if backup_dir.exists():
                    shutil.rmtree(backup_dir)
                shutil.copytree(target, backup_dir)
            shutil.rmtree(target)
        shutil.copytree(sdir, target)
        applied_info = {
            "target": str(target),
            "backup": str(backup_dir) if backup_dir is not None else None,
        }

    manifest = {
        "mode": "apply_to_live" if apply_to_live else "staging_dry_run",
        "staging_dir": str(sdir.resolve()),
        "dll_copied": dll_copied,
        "audit": audit,
        "smoke": smoke,
        "applied_live": applied_info,
    }
    _write_utf8(sdir.parent / "staging_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="自包含零 PyTorch MaaStellaSora joint_engine v4 打包、卫生审计与独立冒烟工具"
    )
    p.add_argument(
        "--staging-dir",
        type=Path,
        default=DEFAULT_STAGING_DIR,
        help=f"暂存输出目录（默认 {DEFAULT_STAGING_DIR}）",
    )
    p.add_argument("--skip-dll", action="store_true", help="跳过复制 stella_sim_native.dll（用于测试纯 NumPy fail-open）")
    p.add_argument("--dll-path", type=Path, default=None, help="可选：显式指定编译好的 stella_sim_native 动态库路径")
    p.add_argument("--skip-smoke", action="store_true", help="跳过独立子进程冒烟检查")
    p.add_argument("--python", type=Path, default=None, help="冒烟检查使用的 Python 解释器（默认当前解释器）")
    p.add_argument("--main-npz", type=Path, default=None, help="可选：冒烟检查用主模型 .npz（留空则纯 NumPy 合成 v4 172/88）")
    p.add_argument("--tiny-npz", type=Path, default=None, help="可选：冒烟检查用 0.55M Tiny-Net .npz（留空则纯 NumPy 合成）")
    p.add_argument(
        "--apply-to-live",
        action="store_true",
        help="危险显式开关：先备份再将已验证暂存包覆盖写入实机 MaaStellaSora 目录（默认关闭，仅暂存演练）",
    )
    p.add_argument(
        "--live-plugin-root",
        type=Path,
        default=DEFAULT_LIVE_PLUGIN_ROOT,
        help="配合 --apply-to-live 使用的实机 climb_tower_neural 目录",
    )
    p.add_argument(
        "--no-inline-backup",
        action="store_true",
        help="配合 --apply-to-live 使用：若已在外部完成正式备份，跳过在实机目录内生成 joint_engine.bak.*",
    )
    return p


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    manifest = stage_joint_engine(
        args.staging_dir,
        include_dll=not bool(args.skip_dll),
        dll_path=args.dll_path,
        run_smoke=not bool(args.skip_smoke),
        python_exe=args.python,
        main_npz=args.main_npz,
        tiny_npz=args.tiny_npz,
        apply_to_live=bool(args.apply_to_live),
        live_plugin_root=args.live_plugin_root,
        no_inline_backup=bool(args.no_inline_backup),
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


if __name__ == "__main__":
    main()
