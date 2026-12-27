"""游戏官方预设码解码器与主力特化队伍配置（首发：光尘沙·源初）。"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import lru_cache
import json
import struct
from typing import Any, Sequence

from . import maa_data_file
from .modifiers import NOTE_INDEX
from .objectives import TieredObjectiveConfig

# B 站「铃儿的猫猫球」光尘沙（源初）一图流 (opus/1261231689288384521) 官方预设码
LIGHT_DUST_GUIDE_PRESET_CODE = "AAAAogAAAHMAAABrzbADZYbJgAAMAGwIABAA"


@dataclass(frozen=True)
class DecodedPresetCode:
    character_ids: tuple[int, int, int]
    core_masks: tuple[tuple[int, int, int, int], ...]   # 每角色 4 核心位 (0/1)
    normal_targets: tuple[tuple[int, ...], ...]         # 每角色 12 普通潜能目标等级 (0..6)


def decode_preset_code(code: str) -> DecodedPresetCode:
    """精确解码《星塔旅人》27 字节 Base64 潜能预设码。

    二进制布局：
    - 字节 0..11: 3 x uint32 big-endian 角色 ID（主控、援护1、援护2）
    - 字节 12..26 (120 bits): 3 x 40 bits，每角色 4 bit 核心掩码 + 12 x 3 bit 普通潜能目标(0..6)
    """
    raw = base64.b64decode(code.strip())
    if len(raw) != 27:
        raise ValueError(f"Expected 27-byte Stella Sora preset payload, got {len(raw)} bytes")
    c1, c2, c3 = struct.unpack(">III", raw[:12])
    bits = "".join(f"{b:08b}" for b in raw[12:])
    core_masks = []
    normal_targets = []
    for idx in range(3):
        chunk = bits[idx * 40 : (idx + 1) * 40]
        core_masks.append(tuple(int(ch) for ch in chunk[:4]))
        targets = tuple(int(chunk[4 + j * 3 : 4 + (j + 1) * 3], 2) for j in range(12))
        if any(t > 6 for t in targets):
            raise ValueError(f"Invalid target level > 6 in preset code: {targets}")
        normal_targets.append(targets)
    return DecodedPresetCode(
        character_ids=(c1, c2, c3),
        core_masks=tuple(core_masks),
        normal_targets=tuple(normal_targets),
    )


@lru_cache(maxsize=1)
def _load_char_role_rarities() -> dict[tuple[int, str], tuple[int, ...]]:
    """从 MaaStellaSora 静态目录加载每角色每个站位的 12 项普通潜能品质序列 (1=稀有, 2=普通)。"""
    cat_path = maa_data_file("potential_name_catalog.json")
    cat = json.loads(cat_path.read_text(encoding="utf-8"))
    by_cr: dict[tuple[int, str], list[dict]] = {}
    for p in cat["potentials"]:
        if p.get("base_max_level", 1) > 1:
            cid = int(p["character_id"])
            for role in p.get("roles", []):
                by_cr.setdefault((cid, role), []).append(p)
    out = {}
    for k, arr in by_cr.items():
        arr.sort(key=lambda x: int(x["potential_id"]))
        out[k] = tuple(int(x["item_rarity"]) for x in arr)
    return out


def preset_code_to_six_pools(code: str) -> tuple[tuple[int, int, int], tuple[tuple[int, ...], ...]]:
    """将官方 27 字节预设码精确拆解为 (主稀有3, 主普通9, 援1稀有3, 援1普通9, 援2稀有3, 援2普通9)。"""
    dec = decode_preset_code(code)
    rar_map = _load_char_role_rarities()
    pools: list[tuple[int, ...]] = []
    for idx, cid in enumerate(dec.character_ids):
        rname = "master" if idx == 0 else "assist"
        rars = rar_map.get((cid, rname))
        targets = dec.normal_targets[idx]
        if rars is not None and len(rars) == 12 and rars.count(1) == 3:
            rare_row = tuple(t for t, r in zip(targets, rars) if r == 1)
            norm_row = tuple(t for t, r in zip(targets, rars) if r != 1)
        else:
            # 兜底：若未来新角色暂未入目录，默认前 3 槽为稀有、后 9 槽为普通
            rare_row = tuple(targets[:3])
            norm_row = tuple(targets[3:])
        pools.append(rare_row)
        pools.append(norm_row)
    return dec.character_ids, tuple(pools)


@dataclass(frozen=True)
class SpecializedTeamSpec:
    """主力队特化配置（用于阶段 2 深度特化与阶段 0/1/2 同口径对比评测）。"""

    team_id: str
    name: str
    tower: str
    lead_element: int
    character_ids: tuple[int, int, int]
    # 6 池目标向量：(主稀有3, 主普通9, 援1稀有3, 援1普通9, 援2稀有3, 援2普通9)
    pools: tuple[tuple[int, ...], ...]
    # 常见主秘纹变体与对应推荐辅秘纹 [(main3, aux_list), ...]
    loadout_variants: tuple[tuple[tuple[int, int, int], tuple[tuple[int, int], ...]], ...]
    objective: TieredObjectiveConfig
    preset_code: str = ""
    notes: str = ""


def build_light_dust_guide_spec() -> SpecializedTeamSpec:
    """光尘沙（源初）一图流实战版（opus/1261231689288384521）。

    对应 StateSpace.md §1.3 的尘沙(162)/火垂(115)/缇莉亚(107) 六池位序：
    - 尘沙 稀有 [裁光折跃516205, 516208, 群星的闪耀516212] -> [6, 0, 6]
    - 尘沙 普通 [觉悟极闪516206, 流光浪影516207, 516209, 516210, 灼目的烈阳516211, 百战的不屈516213, 白影流光破万敌516241, 516242, 启明之星516243]
      一图流优先级：最优先必满 6 级(5项): 裁光折跃/觉悟极闪/群星的闪耀/启明之星/白影流光破万敌；
      次选必满(2项): 流光浪影(6)/灼目的烈阳(6, 9潜底线)；选抓(1项): 百战的不屈(2, 10潜冲极限/可回补)
    - 火垂 稀有 [积光成刃511525, 511530, 纯洁领域511533] -> [4, 0, 6]（纯洁领域必满6，积光成刃选抓/补潜标4）
    - 火垂 普通 [星芒坠落511526, 归刃散华511527, ...] -> [6, 0, 0, 0, 0, 0, 0, 0, 0]（星芒坠落必满6）
    - 缇莉亚 稀有 [顽敌克制510725, 510728, 510733] -> [6, 0, 0]（顽敌克制唯一必满6）
    - 缇莉亚 普通 [...] -> 直接由 LIGHT_DUST_GUIDE_PRESET_CODE 解码得到 (0, 1, 0, 0, 0, 1, 0, 0, 0)（总级数 68）
    """
    # 唯一数据源：直接从官方 27 字节预设码解码，避免与 RAW_META_32 出现 cap=68 vs 69 分裂
    character_ids, pools = preset_code_to_six_pools(LIGHT_DUST_GUIDE_PRESET_CODE)
    # 4 套主流光尘沙主秘纹 + 高契合 8 阶辅秘纹组合
    loadouts = (
        # 1) 尘沙专+尘沙活动专+希娅专（4 音符省心顶配：仅需 光/技伤/暴击/生命）
        ((214066, 214067, 214038), ((214051, 8), (214030, 8), (214010, 8))),
        # 2) 尘沙专+尘沙活动专+火垂专
        ((214066, 214067, 214039), ((214051, 8), (214030, 8), (214010, 8))),
        # 3) 尘沙专+火垂专+希娅专
        ((214066, 214039, 214038), ((214051, 8), (214030, 8), (214067, 8))),
        # 4) 尘沙专+火垂专+晴之花/通用光（与 NoteStateSpace 默认一致）
        ((214066, 214039, 214003), ((214051, 8), (214067, 8), (214030, 8))),
    )
    objective = TieredObjectiveConfig(
        w_must6_level=2.2,
        penalty_must6_unacquired=4.5,
        bonus_all_must6=18.0,
        w_concerto_lv1=4.5,
        bonus_all_concerto_lv1=12.0,
        bonus_graduated=24.0,
        w_secondary_level=0.75,
        w_concerto_extra_level=0.75,
        w_extra_potential=0.04,
        w_note_total=0.01,
        # 一图流第 11 条：主抓技伤(90016)和光(90022)，副抓暴击(90012)
        preferred_note_indices=(NOTE_INDEX[90016], NOTE_INDEX[90022], NOTE_INDEX[90012]),
        w_preferred_note=0.025,
    )
    return SpecializedTeamSpec(
        team_id="light_dust_guide",
        name="光尘沙（源初）· 一图流实战分层版 (9潜必满+10潜冲刺)",
        tower="light_earth",
        lead_element=90022,
        character_ids=character_ids,
        pools=pools,
        loadout_variants=loadouts,
        objective=objective,
        preset_code=LIGHT_DUST_GUIDE_PRESET_CODE,
        notes="共 10 项标 6 级必满核心潜能（尘沙7+火垂2+缇莉亚1），含百战不屈(2)/积光成刃(4)次选与援护跨角色臻藏血包。",
    )


def build_light_dust_843_spec() -> SpecializedTeamSpec:
    """光尘沙 8+4+3 全 6 极限版（严格对应 StateSpace.md §1.2–1.3 原始 15x6 预设）。"""
    base = build_light_dust_guide_spec()
    pools_843 = (
        (6, 0, 6),
        (6, 6, 0, 0, 6, 6, 6, 0, 6),
        (6, 0, 6),
        (6, 6, 0, 0, 0, 0, 0, 0, 0),
        (6, 0, 0),
        (0, 6, 6, 0, 0, 0, 0, 0, 0),
    )
    return SpecializedTeamSpec(
        team_id="light_dust_843",
        name="光尘沙（源初）· 8+4+3 全 6 极限版",
        tower=base.tower,
        lead_element=base.lead_element,
        character_ids=base.character_ids,
        pools=pools_843,
        loadout_variants=base.loadout_variants,
        objective=base.objective,
        preset_code=base.preset_code,
        notes="StateSpace.md §1.2 原始 15 项全 6 极限构筑（普通满额 90，含核心 96）。",
    )


def list_specialized_teams() -> dict[str, SpecializedTeamSpec]:
    specs = (build_light_dust_guide_spec(), build_light_dust_843_spec())
    return {s.team_id: s for s in specs}
