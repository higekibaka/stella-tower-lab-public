# MaaStellaSora 零 PyTorch 联合抓牌与 v4 小网在线规划适配包 (`maa_dropin` & `joint_engine` v4)

本目录提供面向 `MaaStellaSora`（`<MaaStellaSora>/agent/custom/climb_tower_neural/`）的**零 PyTorch 依赖**条件化联合抓牌适配器、参考配置与终局修补顾问，仅依赖 Python 3.10+ 与 `numpy`；通过 `stellalab/stage_maa_dropin.py` 或 `scripts/package_release.py` 打包生成的自包含 `joint_engine/` 支持 **v4 架构（`172/88` 双阶段门控头 + 实机事件对齐 `strict_live_events` + `0.55M` L3 常驻滚演小网 + `f20_exact` 末店精确 Expectimax + ABI v3 原生 C++17 引擎）**，支持按档位原子绑定主网/小网/搜索预设、运行时 CPUID 指令集分发与缺 DLL 自动 fail-open 回退纯 NumPy 贪心。

核心能力：
- **v4 `172/88` 机制感知特征 + 双阶段门控头（向后兼容 v1 `148/68` 与 v2 `160/80`）**：新增 `lead_owned >= 6` 角色抽取权重降档、未满级潜能数、剩余补货与 Lv0 必满 6 预警特征，并用 Sigmoid 门控解耦早期解锁规划与晚期冲满 6；直接对接 `PublicState`、`NoteRuntime` 与商店 `visible_items`（支持奖励页 `returnPhase == "SHOP"` 期间的同代货架保留与扣减）。
- **v4 `0.55M` 蒸馏小网滚演 + `f20_exact` 在线规划（默认开启，可一键熔断）**：F1～F18 走纯 NumPy 约 `4.0～4.6 ms` 直出；F19～F20 触发零未来信息泄漏的 C++17 成对 CRN 两阶段启发式门控搜索（根节点 `8.9M` 主网 + Lv0 必满 6 强制保送、滚演分发 `2.14 MB` `0.55M` `NativeTinyNNModel`；`500 ms` 为软时间预算 + `f20_exact` 状态数上限 `max_states=20,000`；F20 低币无补货末店按期望分层综合总分 `R` 即 `ValTuple = (q_reward, p_grad, p_must6, p_c1)` 精确求解；关闭 `EVENT` 搜索）。在冻结留出集、同种子配对评测（每套件 `N=192` 对，27 臂组合、`5,184` 次整塔运行）中，`v4_univ_tiny_500ms` 在六属 32 队（`5/15`）达 **`67/192 = 34.90%`**（较原版 `cadenza_v2_pure` `50/192 = 26.04%` 提升 `+8.85pp`，配对 `32W/15L`，双尾 McNemar `p=0.0186`），光尘沙专精 500ms 档达 **`126/192 = 65.62%`**（挂机 2-Ply 2000ms 档 **`129/192 = 67.19%`**）。
- **4 档修改道具实时条件化与秘纹完整性防呆**：同一份 `.npz` 权重按 `pot_budget ∈ {0, 5}`（臻藏之酿）与 `note_budget ∈ {0, 15}`（万籁之音）实时切换策略；当实机主位秘纹识别不足 3 张或协奏组不足 6 组时自动标记 `concerto_status = "unknown"`，禁用联合毕业推断与精确修补并安全回退纯潜能评分（`pure_potential_fallback`）。
- **后端可观测性遥测**：单步决策与按局统计显式暴露 `actual_backend`、`fallback_reason`、`tiny_loaded`、`dll_loaded`，并严格区分 `search_configured`（配置开启）与 `search_ready`（原生库与搜索器真实初始化且探针通过）。
- **终局精确修补清单**：结算时调用字典序精确求解器，输出可直接照抄操作的中文「臻藏之酿 + 万籁之音」调级与调音符清单。

---

## 1. 自包含 `joint_engine/` 目录结构与 v4 官方权重 SHA256

通过 `scripts/package_release.py` 或 `python -m stellalab.stage_maa_dropin` 生成的发布包均经过静态 + AST 卫生审计与隔离环境宿主激活冒烟测试，零外部路径与零 `torch` 依赖：

- **宿主适配覆盖文件（7 个，解压至 `<MaaStellaSora>/agent/custom/climb_tower_neural/` 根目录）**：
  - `value_model.py` / `shop.py` / `maa_hook.py` / `settlement_reader.py` / `potential_adapter.py` / `observation.py` / `decision_log.py`（基于 `MaaStellaSora` MIT 基线 `git:e649527db59079ba7966c425bc27e7ea23a23cce` 适配；安装前请校验原版 LF/CRLF 哈希并创建独立时间戳备份目录，安装后会写入 `joint_engine/.installed_overlay.json` 防止后续外部升级文件被静默覆盖）
- **推理引擎目录**：`<MaaStellaSora>/agent/custom/climb_tower_neural/joint_engine/`
  - `stella_sim_native.dll`（`win-x64` 包内置，v4 原生 C++17 整塔模拟 + AVX2+FMA 融合 `8.9M` / `0.55M` 前向引擎，ABI v3，标量回退路径 0 条 VEX/EVEX 指令）
  - `native_sim.py` / `tiny_rollout.py` / `online_search.py` / `f20_exact.py` / `event_parity.py`（自包含 ctypes 桥接、`0.55M` 滚演小网、搜索预设、`f20_exact` 末店精确求解与国服 2.0.0 事件对齐表）
  - `features.py` / `modifiers.py` / `objectives.py` / `advisor.py` / `policy.py` / `config.json`（自包含 `172/88` 特征、字典序修补求解器、动态维度兼容推理器与按档位原子绑定配置）
- **模型权重目录**：`<MaaStellaSora>/agent/custom/climb_tower_neural/models/`

### 1.1 官方 v4 权重与推理模式（`greedy` vs `search`）对照表

| 档位 (`model_profile`) | 权重文件（`models/`） | 精确体积 | 完整 64 位 SHA256 | 纯贪心 `greedy`（无 DLL / `pure-py`） | 在线搜索 `search`（配对应小网 & DLL） |
| --- | --- | ---: | --- | --- | --- |
| **`universal`**（默认全能主力） | `stella_universal_joint_v4.npz` | 36,445,706 B | `016c68f863ed65245a6833917d7d259c4f298363bc5ef6a36d139583888eec48` | `meta32 5/15`: `25.00%` (`48/192`)<br>`meta32 0/0`: **`4.69%`** (`9/192`)<br>`yemao_50 5/15`: **`13.54%`** (`26/192`) | `v4_tiny_500ms`:<br>`meta32 5/15` **`34.90%`** (`67/192`)<br>`0/0` & `yemao_50`: `—`（未跑搜索） |
| **`universal`** 配套滚演小网 | `stella_rollout_tiny_univ_v4.npz` | 2,246,194 B | `8c1071637890c19c3d1bc8bd6699b0cb1ccbfe6f7cc35c9b673a68af01868d7a` | — | 供 `universal` `native_tiny` 使用 |
| **`light_dust_special`** / **`light_dust_afk`** | `stella_light_dust_rsi_v4.npz` | 36,427,222 B | `7743a133cee9b95a34beb722a29a0315a49c167f64ea862355e2b7272b4ec28f` | `light_dust 5/15`: `54.69%` (`105/192`)<br>`yemao_50 5/15`（反例）: `4.69%` | `500ms`: **`65.62%`** (`126/192`)<br>`2-ply 2000ms`: **`67.19%`** (`129/192`) |
| **`light_dust_*`** 配套滚演小网 | `stella_rollout_tiny_ld_v4.npz` | 2,246,182 B | `d8c06e9ba9ac06bdac09315de33b876cc714fafba2c75726365d75c38bb449fc` | — | 供 `light_dust_*` `native_tiny` 使用 |

> 说明：关闭在线搜索（`STELLA_ONLINE_SEARCH=0` 或 `online_search.enabled=false`）或使用无 DLL 的 `pure-py` 包时，引擎自动回退纯 NumPy 贪心（`actual_backend = "direct_joint"` 或 `"direct_joint_fallback"`）。在纯贪心模式下，`meta32 (5/15)` 历史权重 `v2_univ_pure`（`55/192 = 28.65%`）高于 `v4_univ_pure`（`48/192 = 25.00%`），v4 通用主网的完整优势需搭配 `0.55M` 小网与 `stella_sim_native.dll` 发挥。

---

## 2. 档位切换与 `maa_dropin` 调用示例

### 2.1 修改 `joint_engine/config.json`（推荐）

打开 `<MaaStellaSora>/agent/custom/climb_tower_neural/joint_engine/config.json`，修改顶层 `"model_profile"` 即可原子联动对应主网、小网与搜索预设：

- **`"universal"`（默认全能主力）**：绑定 `stella_universal_joint_v4.npz` + `stella_rollout_tiny_univ_v4.npz` + `v4_tiny_500ms`。适合全属性配队（`win-x64` 搜索档 `meta32 5/15` **`34.90%`**；纯贪心 `0/0` 裸凹 **`4.69%`**、纯贪心 Zero-Shot 夜猫咪 50 潜 **`13.54%`**）。
- **`"light_dust_special"`（光尘沙专精 500ms）**：绑定 `stella_light_dust_rsi_v4.npz` + `stella_rollout_tiny_ld_v4.npz` + `v4_tiny_500ms`（光尘沙一图流 `5/15` 在线搜索 **`65.62%`**）。
- **`"light_dust_afk"`（光尘沙挂机 2-Ply 2000ms）**：绑定 `stella_light_dust_rsi_v4.npz` + `stella_rollout_tiny_ld_v4.npz` + `v4_tiny_2ply_afk_2000ms`（光尘沙一图流 `5/15` 在线搜索 **`67.19%`**）。
- **`"cadenza_v2"`**：即时切回原版 `models/v2.npz` 纯潜能模式。
- **环境变量临时覆盖**：启动前设置 `STELLA_JOINT_PROFILE=light_dust_special`（或 `light_dust_afk` / `cadenza_v2`），临时禁用在线搜索设置 `STELLA_ONLINE_SEARCH=0`。
- **重要提醒**：请保持 `"enable_lookahead": false`、`"allow_timeout_override": false`；切勿将光尘沙专精档用于其他队伍。

### 2.2 仓库适配包 `maa_dropin` 调用示例

```python
from maa_dropin import JointMaaAdapter

# 方式 A：按配置文件原子切换档位（支持 universal / light_dust_special / light_dust_afk）
adapter = JointMaaAdapter.from_config_file("maa_dropin/joint_config.json", profile="universal")
print("search_configured:", adapter.search_configured, "search_ready:", adapter.search_ready)

# 方式 B：显式指定主网、0.55M 小网与搜索预设
adapter = JointMaaAdapter.from_config_file(
    "maa_dropin/joint_config.json",
    checkpoint="models/stella_light_dust_rsi_v4.npz",
    tiny_rollout_override="models/stella_rollout_tiny_ld_v4.npz",
    search_preset_override="v4_tiny_2ply_afk_2000ms",
)
```

---

## 3. 修改道具开关、早退建议日志与安全备份回滚

| 模式 | `pot_budget`（臻藏之酿） | `note_budget`（万籁之音） | 适用场景 |
| --- | :---: | :---: | --- |
| 纯裸凹 | `0` | `0` | 不消耗任何修改道具（推荐 `universal`） |
| 仅用臻藏之酿 | `5` | `0` | 只修潜能，音符靠裸刷 |
| 仅用万籁之音 | `0` | `15` | 潜能裸凹，音符靠万籁补齐 6 协奏 |
| 全道具保毕业（默认） | `5` | `15` | 双道具全开，最大化 T0 毕业率 |

- **第 11 层早退建议日志**：`early_reset.enabled` 控制第 11 层起是否开启早退阈值判定——**开启后仅在日志中输出 `[早退建议]` 止损提示日志，不会自动强退或重开当前爬塔对局**。
- **安装前哈希核验、独立时间戳备份与清理旧目录（推荐 `scripts/install_dropin.py` 或指南 PowerShell 脚本）**：
  1. 部署前请运行 `python scripts/install_dropin.py check --maa-root <MaaStellaSora>` 或 `install --maa-root <MaaStellaSora> --zip <stella-maa-dropin-v4.0.0-win-x64.zip>`（仅下载 ZIP 的用户可直接执行 [docs/MAA_DROPIN_GUIDE.md](../docs/MAA_DROPIN_GUIDE.md) 中等效的 PowerShell 脚本）核对 7 个宿主文件的原版 `git:e649527db59079ba7966c425bc27e7ea23a23cce` SHA256（同时兼容 LF git blob 与 Windows CRLF 换行）：确认为原版 `stock` 时创建独立时间戳备份目录 `backup_stock_<timestamp>`；安装后写入 `joint_engine/.installed_overlay.json` 记录已装 overlay 哈希，后续重装/切包时若检测到任意宿主文件被外部更新或手动修改（不匹配 `.installed_overlay.json` 与待装包）则立即报错阻断，绝不静默覆盖；
  2. 解压新包（尤其从 `win-x64` 切换至 `pure-py`）前，**先清空已有的 `joint_engine/` 目录**，避免残留旧 `stella_sim_native.dll`；
  3. 回滚时运行 `python scripts/install_dropin.py rollback --maa-root <MaaStellaSora>`（或指南回滚脚本），先确认当前宿主文件未被外部升级篡改并校验 `backup_stock_<timestamp>` 完整性，再删除 `joint_engine/` 并逐文件恢复原版 7 文件验哈希。

详细部署脚本、可观测性排障与评测报告请参见 [docs/MAA_DROPIN_GUIDE.md](../docs/MAA_DROPIN_GUIDE.md) 与 [docs/BENCHMARKS.md](../docs/BENCHMARKS.md)。
