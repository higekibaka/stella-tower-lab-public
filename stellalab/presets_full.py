"""全谱系真实配队预设库与训练采样器。

包含：
1. 32 套六属性全版本顶配真实预设码（铃儿光尘沙源初 + 夜猫咪 2026-12-05 塔8全属性 31 套）；
2. 广谱程序化真实配队生成器（60~115 级，覆盖前排单核、后排单核、双核低辅、三核均衡与血包位）；
3. 原版 4,960 目录无缝混合，确保一套通用联合底座通杀全部已有与未来新角色。
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from random import Random
from typing import Sequence

from . import ensure_trainer_on_path, maa_data_file
from .teams import (
    LIGHT_DUST_GUIDE_PRESET_CODE,
    _load_char_role_rarities,
    decode_preset_code,
    preset_code_to_six_pools,
)

# 元素中文 -> (塔名, 主控元素音符 ID, 元素 EET)
ELEMENT_META = {
    "水": ("water_wind", 90018, 1),
    "火": ("fire_dark", 90019, 2),
    "土": ("light_earth", 90021, 3),
    "风": ("water_wind", 90020, 4),
    "光": ("light_earth", 90022, 5),
    "暗": ("fire_dark", 90023, 6),
}

# 经实机与 character_name_catalog.json 校验的全角色真实属性 -> 对应元素音符 ID
# 关键跨属主控：160 薇洛（盛夏）= 水(90018)，156 小禾 = 土(90021)
CHARACTER_ELEMENT_NOTE: dict[int, int] = {
    103: 90019,  # 琥珀 - 火
    107: 90022,  # 缇莉娅 - 光
    108: 90019,  # 卡西米拉 - 火
    110: 90023,  # 翡冷翠 - 暗
    111: 90018,  # 鸢尾 - 水
    112: 90020,  # 尘沙 - 风
    113: 90018,  # 师渺 - 水
    114: 90019,  # 猫眼 - 火
    115: 90022,  # 火垂 - 光
    116: 90021,  # 岭川 - 土
    117: 90022,  # 璟麟 - 光
    118: 90023,  # 科洛妮丝 - 暗
    119: 90020,  # 花原 - 风
    120: 90020,  # 卡娜丝 - 风
    121: 90019,  # 枫 - 火
    123: 90020,  # 杏子 - 风
    125: 90018,  # 苍兰 - 水
    126: 90019,  # 紫槿 - 火
    127: 90018,  # 特丽莎 - 水
    130: 90018,  # 多娜 - 水
    132: 90022,  # 密涅瓦 - 光
    133: 90020,  # 夏花 - 风
    134: 90019,  # 冬香 - 火
    135: 90023,  # 雾语 - 暗
    137: 90020,  # 埃莉诺 - 风
    139: 90018,  # 艾蕾 - 水
    140: 90021,  # 斯帕克拉 - 土
    141: 90019,  # 赤霞 - 火
    142: 90023,  # 珂赛特 - 暗
    143: 90020,  # 风影 - 风
    144: 90018,  # 千都世 - 水
    145: 90023,  # 乙叶 - 暗
    147: 90023,  # 焦糖 - 暗
    149: 90021,  # 格芮 - 土
    150: 90022,  # 菈露 - 光
    155: 90022,  # 希娅 - 光
    156: 90021,  # 小禾 - 土（进风队仍为土系跨塔主控！）
    157: 90023,  # 花铃 - 暗
    158: 90019,  # 菈露（圣夜） - 火
    159: 90021,  # 科洛妮丝（新春） - 土
    160: 90018,  # 薇洛（盛夏） - 水（进风队仍为水系主控！）
    161: 90021,  # 优叶 - 土
    162: 90022,  # 尘沙（源初） - 光
}

RAW_META_32 = (
    ("light_dust_guide", "光", "尘沙/火垂/缇莉亚(一图流源初)", LIGHT_DUST_GUIDE_PRESET_CODE),
    ("light_dust_yemao", "光", "尘沙/火垂/缇莉亚(夜猫咪50潜)", "AAAAogAAAHMAAABrzbADbYbFkAgMAGyQACQA"),
    ("light_shia_huochui_tiliya", "光", "希娅/火垂/缇莉亚", "AAAAmwAAAHMAAABrzbAABYIwBsNsAMwWAGAG"),
    ("light_shia_minerva_tiliya", "光", "希娅/密涅瓦/缇莉亚低辅", "AAAAmwAAAIQAAABrzbAABYIwAsgsAMw2AGAG"),
    ("water_airei_dona_willow_skill", "水", "艾蕾/多娜/薇洛技伤", "AAAAiwAAAKAAAACCzbADBAYwBsBsBs2ASAwA"),
    ("water_airei_teresa_willow_mark", "水", "艾蕾/特丽莎/薇洛印记", "AAAAiwAAAKAAAAB/MAbDZDDNhgAMBqyAAA2Q"),
    ("water_airei_dona_willow_mark", "水", "艾蕾/多娜/薇洛印记", "AAAAiwAAAKAAAACCMAbDZDDNhgAMBs2ACQwA"),
    ("water_airei_dona_teresa", "水", "艾蕾/多娜/特丽莎", "AAAAiwAAAIIAAAB/zbADBAbNgEBsAJyAAA2w"),
    ("water_airei_canglan_teresa", "水", "艾蕾/苍兰/特丽莎", "AAAAiwAAAH0AAAB/zbADBAZtgFgBgJyAAA2w"),
    ("water_chitose_dona_willow", "水", "千都世/多娜/薇洛", "AAAAkAAAAIIAAACgMAZLZADNgEBsADAGwGwG"),
    ("dark_hualing_otoha_cosette_ult", "暗", "花铃/乙叶/珂赛特大招", "AAAAnQAAAJEAAACOzbALADDNkBsAAGyAwAww"),
    ("dark_hualing_otoha_cosette_aa", "暗", "花铃/乙叶/珂赛特普攻", "AAAAnQAAAJEAAACOMAbLYAYwBhtkAGyAwAww"),
    ("dark_hualing_willow_cosette", "暗", "花铃/薇洛/珂赛特", "AAAAnQAAAKAAAACOzYADBLAwAsNsAGyAwAww"),
    ("dark_florence_otoha_cosette_ult", "暗", "翡冷翠/乙叶/珂赛特大招", "AAAAbgAAAJEAAACOzNgYAIbNsBsAAG2AwAww"),
    ("dark_florence_otoha_cosette_skill", "暗", "翡冷翠/乙叶/珂赛特技伤", "AAAAbgAAAJEAAACOzNgYAIYwBltgAG2AwAww"),
    ("dark_wuyu_otoha_cosette", "暗", "雾语/乙叶/珂赛特过渡", "AAAAhwAAAJEAAACOzIABJBAwBhtkAG2AwAww"),
    ("fire_cat_maple_zijin_mark", "火", "猫眼/枫/紫槿标记", "AAAAcgAAAHkAAAB+MAbJbADNsAMEAMwyGAGA"),
    ("fire_cat_maple_zijin_bomb", "火", "猫眼/枫/紫槿炸弹", "AAAAcgAAAHkAAAB+zbAJDADNsAMEAMwyGAGA"),
    ("fire_cat_maple_lalu", "火", "猫眼/枫/菈露追协奏", "AAAAcgAAAHkAAACeMAbJbADNsAMEAMQAGQwG"),
    ("fire_dongxiang_lalu_zijin_ult", "火", "冬香/菈露/紫槿大招", "AAAAhgAAAJ4AAAB+MAIbBDbEABkMBqw2GAGA"),
    ("fire_dongxiang_lalu_zijin_mix", "火", "冬香/菈露/紫槿混大招", "AAAAhgAAAJ4AAAB+MAbDADbCABgMBsw2GAGA"),
    ("earth_spa_xiaohe_youye", "土", "斯帕/小禾/优叶", "AAAAjAAAAKEAAACczbAZBAAwBshsAMGAGA2G"),
    ("earth_spa_xiaohe_chunke_sup", "土", "斯帕/小禾/春柯纯辅", "AAAAjAAAAJwAAACfzbAaBADBgBgNhpWQAGAw"),
    ("earth_spa_xiaohe_chunke_rose", "土", "斯帕/小禾/春柯玫瑰", "AAAAjAAAAJwAAACfzbAZBADBgBgJhs2QAGAw"),
    ("earth_xiaohe_gerui_youye", "土", "小禾/格芮/优叶", "AAAAnAAAAJUAAAChwYALbAZgAFssAM2wGAwA"),
    ("earth_xiaohe_gerui_tiliya", "土", "小禾/格芮/缇莉亚双核", "AAAAnAAAAJUAAABrUYILbAZgAFssAMGAAGQW"),
    ("earth_gerui_xiaohe_lingchuan", "土", "格芮/小禾/岭川", "AAAAlQAAAJwAAAB0MAbHbADBgBgMDmGAAGBA"),
    ("wind_willow_xiahua_elino", "风", "薇洛/夏花/埃利诺", "AAAAoAAAAIkAAACFMAbDYJDMMANsADAAS2wA"),
    ("wind_fengying_xingzi_elino", "风", "风影/杏子/埃利诺后排单核", "AAAAjwAAAIkAAAB7zSAJDAAwBsNsAKGGwCwA"),
    ("wind_xiaohe_elino_xiahua", "风", "小禾/埃利诺/夏花", "AAAAnAAAAIUAAACJMYDIYZAwAFtsAMwwAywA"),
    ("wind_xiaohe_elino_xingzi", "风", "小禾/埃利诺/杏子", "AAAAnAAAAIkAAAB7MIDIYZDNsABsAKAGwAyC"),
    ("wind_kanas_elino_xingzi", "风", "卡娜斯/埃利诺/杏子", "AAAAeAAAAIkAAAB7zJAJDADNsBsAAKAGwAyQ"),
)


@dataclass(frozen=True)
class MetaTeamPreset:
    team_id: str
    element: str
    name: str
    tower: str
    lead_element: int
    element_eet: int
    character_ids: tuple[int, int, int]
    pools: tuple[tuple[int, ...], ...]
    preset_code: str


@lru_cache(maxsize=1)
def _load_character_catalog() -> dict[int, dict]:
    """加载 MaaStellaSora character_name_catalog.json，校验角色 ID 与元数据。"""
    cat_path = maa_data_file("character_name_catalog.json")
    if not cat_path.is_file():
        return {}
    cat = json.loads(cat_path.read_text(encoding="utf-8"))
    return {int(c["character_id"]): c for c in cat.get("characters", [])}


def resolve_character_lead_element(character_id: int, fallback_element: str | None = None) -> int:
    """按主控角色 ID 精确解析主控真实元素音符 ID（严禁按攻略分区盲标）。"""
    cid = int(character_id)
    cat = _load_character_catalog()
    entry = cat.get(cid)
    if entry is not None:
        # 若未来目录新增 element_note_id / element 字段，优先直读目录
        if "element_note_id" in entry:
            return int(entry["element_note_id"])
        if "element" in entry and entry["element"] in ELEMENT_META:
            return ELEMENT_META[entry["element"]][1]
    if cid in CHARACTER_ELEMENT_NOTE:
        return CHARACTER_ELEMENT_NOTE[cid]
    if fallback_element is not None and fallback_element in ELEMENT_META:
        return ELEMENT_META[fallback_element][1]
    raise KeyError(f"Unknown lead character_id={cid} without element mapping")


@lru_cache(maxsize=1)
def load_meta_32_presets() -> tuple[MetaTeamPreset, ...]:
    """加载全部 32 套六属性真实顶配预设（lead_element 严格按主控 character_ids[0] 真实属性映射）。"""
    out = []
    for pid, elem, name, code in RAW_META_32:
        tower, _section_note, eet = ELEMENT_META[elem]
        cids, pools = preset_code_to_six_pools(code)
        lead_note = resolve_character_lead_element(cids[0], fallback_element=elem)
        out.append(
            MetaTeamPreset(
                team_id=pid,
                element=elem,
                name=name,
                tower=tower,
                lead_element=lead_note,
                element_eet=eet,
                character_ids=cids,
                pools=pools,
                preset_code=code,
            )
        )
    return tuple(out)


def draw_setup_for_element(
    seed: int,
    tower: str,
    lead_element: int,
    rules,
    *,
    disc_eet: int | None = None,
) -> object:
    """为指定属性/塔抽一套真实 5 星主辅秘纹（与上游 loadout 协议一致，允许 15% 跨属缺音符场景）。"""
    ensure_trainer_on_path()
    from stella.joint_current.loadouts import NOTE_ELEMENT_EET, _loadout_index
    from stella.note_rules import NoteSetup, TOWER_ELEMENTS

    rng = Random(seed)
    index = _loadout_index(rules.source_path)
    # 若本身已是跨塔主控（如小禾土进水风塔），保留真实跨塔主控；否则 15% 概率模拟跨塔场景
    eff_lead = lead_element
    if lead_element in TOWER_ELEMENTS[tower] and rng.random() < 0.15:
        other_elems = [e for e in NOTE_ELEMENT_EET if e not in TOWER_ELEMENTS[tower]]
        eff_lead = rng.choice(other_elems)
    eet = int(disc_eet) if disc_eet is not None else NOTE_ELEMENT_EET[lead_element]
    pool = index[eet]
    concentrated = rng.random() < 0.65
    record = rng.choice(pool.concentrated if (concentrated and pool.concentrated) else pool.all_combinations)
    main = tuple(rng.sample(record.discs, 3))
    best_count = 2 + rng.getrandbits(1)
    auxiliary = []
    for tier in record.auxiliary_tiers:
        take = min(best_count - len(auxiliary), len(tier))
        auxiliary.extend(rng.sample(tier, take))
        if len(auxiliary) == best_count:
            break
    if len(auxiliary) < 3:
        rem = [d for d in record.auxiliary_candidates if d not in auxiliary]
        if rem:
            auxiliary.append(rng.choice(rem))
    return NoteSetup(
        tower=tower,
        main_disc_ids=main,
        auxiliary_discs=tuple((disc, 8) for disc in auxiliary),
        lead_element=eff_lead,
    )


def sample_broad_spectrum_pools(rng: Random) -> tuple[tuple[int, ...], ...]:
    """程序化生成广谱真实玩家配队预设（覆盖前排单核、后排单核、双核低辅、三核均衡四大形态）。

    刻意覆盖 56~102 级（9~15 项必满 6 级 + 0~4 项低级次选/补位），让通用模型对任何未来新流派强泛化。
    """
    archetype = rng.choice(("front_hypercarry", "back_hypercarry", "duo_low_sup", "balanced_trio"))
    if archetype == "front_hypercarry":
        # 类似光尘沙：主控 6~8 张必满，援护1 1~3 张，援护2 1~2 张
        m6_counts = [rng.randint(6, 8), rng.randint(1, 3), rng.randint(1, 2)]
    elif archetype == "back_hypercarry":
        # 类似风影/雾语带后排大C：主控 1~3 张凑数，后排主抓 4~6 + 3~5 张
        m6_counts = [rng.randint(1, 3), rng.randint(4, 6), rng.randint(3, 5)]
        if rng.getrandbits(1):
            m6_counts[1], m6_counts[2] = m6_counts[2], m6_counts[1]
    elif archetype == "duo_low_sup":
        # 双核 + 1 名低辅工具人
        m6_counts = [rng.randint(4, 6), rng.randint(4, 5), rng.randint(1, 2)]
        if rng.getrandbits(1):
            m6_counts[1], m6_counts[2] = m6_counts[2], m6_counts[1]
    else:
        # 均衡三核（11~14 张必满）
        m6_counts = [rng.randint(3, 5), rng.randint(3, 5), rng.randint(3, 5)]

    pools = []
    for r_idx, m6 in enumerate(m6_counts):
        # 分配稀有(3槽)和普通(9槽)
        rare_m6 = min(3, max(1 if m6 >= 1 else 0, rng.randint(max(0, m6 - 9), min(3, m6))))
        norm_m6 = m6 - rare_m6
        rare_row = [6] * rare_m6 + [0] * (3 - rare_m6)
        norm_row = [6] * norm_m6 + [0] * (9 - norm_m6)
        # 随机插入 0~2 个次要目标 (1/2/3/4 级) 模拟真实补位/过渡预设
        n_sec = rng.randint(0, 2)
        for _ in range(n_sec):
            sec_lv = rng.choice((1, 2, 3, 4))
            zeros_n = [i for i, v in enumerate(norm_row) if v == 0]
            zeros_r = [i for i, v in enumerate(rare_row) if v == 0]
            if zeros_r and rng.random() < 0.25:
                rare_row[rng.choice(zeros_r)] = sec_lv
            elif zeros_n:
                norm_row[rng.choice(zeros_n)] = sec_lv
        rng.shuffle(rare_row)
        rng.shuffle(norm_row)
        pools.append(tuple(rare_row))
        pools.append(tuple(norm_row))
    return tuple(pools)


def sample_universal_task(
    rng: Random,
    catalogue: Sequence,
    rules,
) -> tuple[str, tuple[tuple[int, ...], ...], object]:
    """按 35% 顶配32队 + 35% 广谱单核/双核/后排核 + 30% 原版4960目录 抽取一局全谱系训练任务。"""
    ensure_trainer_on_path()
    from stella.joint_current.loadouts import draw_setup

    u = rng.random()
    seed_setup = rng.randrange(1, 2**62)
    if u < 0.35:
        meta = rng.choice(load_meta_32_presets())
        # 对每个池做随机置换扰动（保持合法品质归属，打破固定槽位记忆）
        pools = []
        for row in meta.pools:
            lst = list(row)
            rng.shuffle(lst)
            pools.append(tuple(lst))
        setup = draw_setup_for_element(
            seed_setup, meta.tower, meta.lead_element, rules, disc_eet=meta.element_eet
        )
        return meta.team_id, tuple(pools), setup
    elif u < 0.70:
        pools = sample_broad_spectrum_pools(rng)
        setup = draw_setup(seed_setup, rules=rules)
        return "broad_spectrum", pools, setup
    else:
        preset = rng.choice(catalogue)
        setup = draw_setup(seed_setup, rules=rules)
        return preset.name, preset.pools, setup
