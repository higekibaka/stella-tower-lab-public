# MaaStellaSora 零 PyTorch 适配包说明（`maa_dropin` & `joint_engine` v4）

这是面向**旧版 `MaaStellaSora v1.10.2`（`git:e649527`）**的联合抓牌与结算修补适配包，只依赖嵌入式 Python 3.10+ 和 `numpy`，不需要 PyTorch。

> [!WARNING]
> **仅限 `MaaStellaSora v1.10.2`（`git:e649527`）**：上游 `v1.13.0+` 已经原生内置了潜能＋协奏联合决策并重构了相关模块，**请不要把这个适配包覆盖到 `v1.13.0+` 上**（`scripts/install_dropin.py` 会按哈希自动拦住）。

主要包含：
- **v4 `172/88` 机制特征与双阶段门控头**：向下兼容 v1 `148/68` 与 v2 `160/80`，显式编码 `lead_owned >= 6` 抽卡降权、剩余补货与 `Lv0` 必满 6 预警，用 Sigmoid 门控区分早期解锁和后期冲满 6；直接对接 `PublicState`、`NoteRuntime` 与商店 `visible_items`（奖励页 `returnPhase == "SHOP"` 时保留并扣减同代货架）。
- **F1～F18 直出 + F19～F20 小网在线搜索（默认开启，可随时关闭）**：F1～F18 纯 NumPy 约 `4.0～4.6 ms` 直出；F19～F20 调 C++17 引擎（根节点 `8.9M` 主网并保送 `Lv0` 必满 6 候选，滚演用 `2.14 MB` `0.55M` `NativeTinyNNModel`，`500 ms` 软时间预算），F20 低币无补货末店按期望分层总分 `R`（`ValTuple = (q_reward, p_grad, p_must6, p_c1)`）做 `f20_exact` 精确求解（上限 `max_states=20,000`），搜索不介入 `EVENT` 阶段。在留出集同种子配对评测（每套 `N=192` 对，27 臂共 `5,184` 次运行）中，`v4_univ_tiny_500ms` 在 `meta32 (5/15)` 达 **`67/192 = 34.90%`**（比原版 `50/192 = 26.04%` 高 `+8.85pp`，`32W/15L`，双尾 McNemar `p=0.0186`），光尘沙专精 500ms 档达 **`126/192 = 65.62%`**（2-Ply 2000ms 档 **`129/192 = 67.19%`**）。
- **4 档修改道具切换与识图不全回退**：同一份 `.npz` 权重按 `pot_budget ∈ {0, 5}`（臻藏之酿）和 `note_budget ∈ {0, 15}`（万籁之音）动态切换策略。主位秘纹没认全（少于 3 张或协奏组少于 6 组）时标记 `concerto_status = "unknown"`，自动退回纯潜能评分（`pure_potential_fallback`）。
- **日志状态字段**：单步决策与按局统计都会输出 `actual_backend`、`fallback_reason`、`tiny_loaded`、`dll_loaded`，并区分 `search_configured`（配置是否打开）与 `search_ready`（原生库和搜索器是否真的就绪）。
- **结算中文调级清单**：结算时调用精确求解器，在日志打印可直接照抄的「臻藏之酿 + 万籁之音」加减清单。

---

## 1. 目录组成与 v4 权重校验

打进 `.zip` 的内容均已去掉本地绝对路径和 `torch` 依赖：

- **7 个宿主覆盖文件**（解压到 `<MaaStellaSora>/agent/custom/climb_tower_neural/` 根目录）：`value_model.py`、`shop.py`、`maa_hook.py`、`settlement_reader.py`、`potential_adapter.py`、`observation.py`、`decision_log.py`（基于 `MaaStellaSora` `git:e649527db59079ba7966c425bc27e7ea23a23cce`）。安装时会先核对原版 SHA256（兼容 LF/CRLF）并创建带时间戳的备份目录，再写入 `joint_engine/.installed_overlay.json` 防止后续外部更新被静默覆盖。
- **`joint_engine/` 推理目录**：
  - `stella_sim_native.dll`（仅 `win-x64` 包附带，C++17 ABI v3，标量回退路径不含 VEX/EVEX 指令）
  - `native_sim.py`、`tiny_rollout.py`、`online_search.py`、`f20_exact.py`、`event_parity.py`（ctypes 桥接、滚演小网、搜索预设、`f20_exact` 末店求解与国服 2.0.0 事件对齐表）
  - `features.py`、`modifiers.py`、`objectives.py`、`advisor.py`、`policy.py`、`config.json`（`172/88` 特征、精确修补求解器、兼容推理器与配置文件）
- **`models/` 权重目录**：把从 Release 下载的 `.npz` 权重放到这里（保留原版 `v2.npz`）。

### 1.1 官方 v4 权重与成绩对照

| 档位 (`model_profile`) | 权重文件（`models/`） | 大小 | SHA256 | 纯贪心 `greedy`（无 DLL） | 在线搜索 `search`（+ 小网 & DLL） |
| --- | --- | ---: | --- | --- | --- |
| **`universal`**（默认通用） | `stella_universal_joint_v4.npz` | 36,445,706 B | `016c68f863ed65245a6833917d7d259c4f298363bc5ef6a36d139583888eec48` | `meta32 5/15`: `25.00%` (`48/192`)<br>`meta32 0/0`: **`4.69%`** (`9/192`)<br>`yemao_50 5/15`: **`13.54%`** (`26/192`) | `v4_tiny_500ms`:<br>`meta32 5/15` **`34.90%`** (`67/192`)<br>`0/0` 与 `yemao_50`: `—`（未跑搜索） |
| **`universal`** 配套小网 | `stella_rollout_tiny_univ_v4.npz` | 2,246,194 B | `8c1071637890c19c3d1bc8bd6699b0cb1ccbfe6f7cc35c9b673a68af01868d7a` | — | 供 `universal` `native_tiny` 使用 |
| **`light_dust_special`** / **`light_dust_afk`** | `stella_light_dust_rsi_v4.npz` | 36,427,222 B | `7743a133cee9b95a34beb722a29a0315a49c167f64ea862355e2b7272b4ec28f` | `light_dust 5/15`: `54.69%` (`105/192`)<br>`yemao_50 5/15`（反例）: `4.69%` | `500ms`: **`65.62%`** (`126/192`)<br>`2-ply 2000ms`: **`67.19%`** (`129/192`) |
| **`light_dust_*`** 配套小网 | `stella_rollout_tiny_ld_v4.npz` | 2,246,182 B | `d8c06e9ba9ac06bdac09315de33b876cc714fafba2c75726365d75c38bb449fc` | — | 供 `light_dust_*` `native_tiny` 使用 |

> 注：用 `pure-py` 包或关闭在线搜索（`STELLA_ONLINE_SEARCH=0` / `online_search.enabled=false`）时，会自动回退到纯 NumPy 贪心（`actual_backend = "direct_joint"` 或 `"direct_joint_fallback"`）。纯贪心模式下，`meta32 (5/15)` 历史权重 `v2_univ_pure`（`55/192 = 28.65%`）比 `v4_univ_pure`（`48/192 = 25.00%`）更高；`v4` 通用主网要配 `0.55M` 小网和 `stella_sim_native.dll` 才能发挥全部效果。

---

## 2. 切换档位与调用示例

### 2.1 修改 `joint_engine/config.json`

改顶层 `"model_profile"` 就会同步切换对应的主网、滚演小网和搜索参数：

- **`"universal"`（默认）**：`stella_universal_joint_v4.npz` + `stella_rollout_tiny_univ_v4.npz` + `v4_tiny_500ms`。多队日常用这个档（搜索 `meta32 5/15` **`34.90%`**；纯贪心 `0/0` **`4.69%`**、Zero-Shot 夜猫咪 50 潜 **`13.54%`**）。
- **`"light_dust_special"`**：`stella_light_dust_rsi_v4.npz` + `stella_rollout_tiny_ld_v4.npz` + `v4_tiny_500ms`（只刷光尘沙一图流，`5/15` 在线搜索 **`65.62%`**）。
- **`"light_dust_afk"`**：`stella_light_dust_rsi_v4.npz` + `stella_rollout_tiny_ld_v4.npz` + `v4_tiny_2ply_afk_2000ms`（只刷光尘沙一图流，挂机 2-Ply 搜索 **`67.19%`**）。
- **`"cadenza_v2"`**：切回原版 `models/v2.npz` 纯潜能模式。
- **临时环境变量**：启动前设 `STELLA_JOINT_PROFILE=light_dust_special`（或 `light_dust_afk` / `cadenza_v2`）可临时换档；设 `STELLA_ONLINE_SEARCH=0` 可临时关掉在线搜索。
- **保持这两个默认开关别动**：`"enable_lookahead": false`、`"allow_timeout_override": false`；其他队伍别用光尘沙专精档。

### 2.2 Python 直接调用 `maa_dropin`

```python
from maa_dropin import JointMaaAdapter

# 按配置文件选档（universal / light_dust_special / light_dust_afk）
adapter = JointMaaAdapter.from_config_file("maa_dropin/joint_config.json", profile="universal")
print("search_configured:", adapter.search_configured, "search_ready:", adapter.search_ready)

# 或者手动指定主网、0.55M 小网和搜索预设
adapter = JointMaaAdapter.from_config_file(
    "maa_dropin/joint_config.json",
    checkpoint="models/stella_light_dust_rsi_v4.npz",
    tiny_rollout_override="models/stella_rollout_tiny_ld_v4.npz",
    search_preset_override="v4_tiny_2ply_afk_2000ms",
)
```

---

## 3. 道具预算、早退提示与备份还原

| 模式 | `pot_budget`（臻藏之酿） | `note_budget`（万籁之音） | 适用场景 |
| --- | :---: | :---: | --- |
| 纯裸凹 | `0` | `0` | 不用任何修改道具（推荐配合 `universal`） |
| 仅用臻藏之酿 | `5` | `0` | 只修潜能，音符靠裸刷 |
| 仅用万籁之音 | `0` | `15` | 潜能裸凹，音符靠万籁补齐 6 协奏 |
| 双道具全开（默认） | `5` | `15` | 最大化毕业率 |

- **第 11 层早退提示**：`early_reset.enabled` 默认 `false`。打开后只会在预测毕业率低于阈值时打印一条 `[早退建议]` 日志，**不会自动中止或重开对局**。
- **安装与还原**：有本源码仓时，推荐直接用 `scripts/install_dropin.py`：
  1. `check` / `install` 会按 LF 归一化核对 7 个原版 `git:e649527db59079ba7966c425bc27e7ea23a23cce` 文件的 SHA256（同时兼容 LF 和 CRLF），首次安装自动建 `backup_stock_<timestamp>` 备份，并写入 `joint_engine/.installed_overlay.json`；后续重装或切包如果发现宿主文件被改过，会直接报错拦下。
  2. 解压新包（特别是从 `win-x64` 切到 `pure-py`）前，会先清空旧的 `joint_engine/` 目录，免得残留旧 `stella_sim_native.dll`。
  3. 还原时运行 `rollback`，先核对备份和当前宿主状态没被外部升级覆盖，再删掉 `joint_engine/` 并按哈希恢复 7 个原版文件。只下载了 `.zip` 包时，直接用 [docs/MAA_DROPIN_GUIDE.md](../docs/MAA_DROPIN_GUIDE.md) 里的 PowerShell 脚本。

更多排障说明和评测细节见 [docs/MAA_DROPIN_GUIDE.md](../docs/MAA_DROPIN_GUIDE.md) 和 [docs/BENCHMARKS.md](../docs/BENCHMARKS.md)。
