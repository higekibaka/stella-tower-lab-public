# Stella Tower Lab

面向《星塔旅人》（*Stella Sora*）的**条件化潜能、音符与协奏联合决策模型（v4）**及**公开态零未来信息泄漏 C++17 原生在线规划引擎**。

本项目基于 [dango636/StellaSora-Tower-Research](https://github.com/dango636/StellaSora-Tower-Research) 开源的 `Cadenza-II`（MIT，4.90M 纯潜能价值核）热启动，支持国服 2.0.0 纪录修改道具（**臻藏之酿 `0/5`** 与**万籁之音 `0/15`**）4 档动态条件切换，并提供**零 PyTorch 依赖**的 [MaaStellaSora](https://github.com/MaaStellaSora/MaaStellaSora) 自包含热插拔实验适配包与终局中文精确修补清单。

> [!WARNING]
> **版本兼容性声明（重要）**：本仓库中的 `maa_dropin/host_overlay` 热插拔覆盖包与打包 ZIP 仅针对**历史基线 `MaaStellaSora v1.10.2`（`git:e649527`）**。上游 `MaaStellaSora v1.13.0+`（及 PR `#159` `one.npz`）已原生内置潜能＋音符联合模型并重构了全部宿主模块，**请勿将旧版覆盖包跨大版本安装至 `v1.13.0+`**（`scripts/install_dropin.py` 哈希门禁亦会自动拦截）。本仓库现主要作为 **`v4.0.0` 独立研究归档、修补算法与 5,184 局配对评测复现仓**。

> [!IMPORTANT]
> **适用范围与能力边界声明（请务必阅读）**
> 1. **纯 NumPy 贪心 vs C++17 在线搜索**：在冻结留出集、同种子配对评测（`meta32 5/15`，32 支队伍簇、`N=192` 对）中，通用主网 `v4_univ_pure` 在纯 NumPy 贪心模式下为 `48/192 = 25.00%`——相对历史联合贪心 `v2_univ_pure`（`55/192 = 28.65%`）的 **`-7` 局差值 100% 集中在 `must6=10` 小桶（`14/18 → 7/18`）**，其余 `174` 局（`must6=11～13`）两者完全同为 `41/174 = 23.56%`（同时 `v4_univ_pure` 纯贪心在 `c1=100%`、`0/0` 零道具 `9/192 = 4.69%` 与 Zero-Shot 夜猫咪 50 潜 `26/192 = 13.54%` 取得最高值）。配合 `0.55M` 滚演小网与 `f20_exact` 末店精确求解（`v4_univ_tiny_500ms`）后，`meta32 (5/15)` 提升至 **`67/192 = 34.90%`**（较原版 `cadenza_v2_pure` `50/192 = 26.04%` 净增 **`+8.85pp`**，配对 `32W/15L`，精确双尾 McNemar `p=0.0186`；较上一代搜索 `v3_univ_500ms` `+2.08pp`，`p=0.6718` 未达统计显著，但平均触发延迟快 `4.3×` 且 `deadline_hit` 为 `0.00%`）。若集成环境禁止加载 C++ 动态库、仅运行纯 Python/NumPy 贪心，在 `meta32 (5/15)` 上 **`v2_univ_pure`（`28.65%`）** 仍是更高的纯贪心基线。
> 2. **通用权重 vs 单队专精权重**：`light_dust_special` / `light_dust_afk`（`stella_light_dust_rsi_v4.npz`）为光尘沙一图流单队专精权重，跨队泛化会严重回撤（Zero-Shot 夜猫咪 50 潜纯贪心跌至 `9/192 = 4.69%`），**严禁作为多队玩家的默认权重**；日常全属性通用场景请始终使用 `universal`。
> 3. **客户端验证范围**：全部实机对照审计与联调均在**国服 2.0.0 Windows x64 客户端**完成；**日服（JP）尚未经过实机验证**。

---

## 核心特性

- **Dueling Prior-Anchored FiLM 联合网络 + `172/88` 机制感知特征 + 双阶段门控头**：冻结 `Cadenza-II` 4.90M 纯潜能核，叠加约 4.19M 条件化联合残差头；`172/88` 维特征向后兼容 v1（`148/68`）与 v2（`160/80`），引入 Sigmoid 门控解耦早期解锁规划与晚期冲满 6 阶段，显式编码主控持有张数 `lead_owned >= 6` 权重降档、剩余补货与 `Lv0` 必满 6 风险。
- **`0.55M` L3 常驻蒸馏小网 + `f20_exact` 末店精确求解**：根节点保留完整 `8.9M` 主网评分与 `Lv0` 必满 6 候选保送，1-ply 采用两阶段成对筛选启发式门控并将深层批量滚演分发至 `2.14 MB`（557,349 参数）`RolloutTinyNet`（纯 CPU 滚演提速 **`12.63×`**，`500 ms` 为软时间预算 + `f20_exact` 状态数上限 `max_states=20,000`）；F20 低币无补货末商店切换零泄漏精确 Expectimax（`f20_exact`，按期望分层综合总分 `R` 即 `ValTuple = (q_reward, p_grad, p_must6, p_c1)` 字典序择优）；剔除 `EVENT` 在线搜索阶段。
- **零依赖 C++17 ABI v3 原生引擎、零 VEX 标量回退与完备可观测性**：`stella_sim_native.dll` 融合整塔模拟、字典序精确终局修补、AVX2+FMA 前向与 `steady_clock` 自适应守门；运行时通过 `CPUID + OS XSAVE` 动态分发，标量回退路径严格保持 **0 条 VEX/EVEX 指令**；适配器显式暴露 `actual_backend / fallback_reason / tiny_loaded / dll_loaded` 与 `search_configured / search_ready`，缺失 DLL 时自动无异常回退纯 NumPy 贪心，主秘纹识别不全时自动标记 `unknown` 并回退纯潜能评分。
- **国服 2.0.0 实机事件对齐与 4 档修改道具条件化**：默认开启 `strict_live_events=True` 过滤实机界面不存在的 `SKIP_EVENT` 选项；同一套 `.npz` 权重按 `pot_budget ∈ {0, 5}`、`note_budget ∈ {0, 15}` 动态切换策略，并在结算时输出中文可执行「臻藏之酿 + 万籁之音」修补清单。

---

## 冻结留出集、同种子配对评测成绩速览

评测协议：开发集（`DEV_SEED=2026970000` / `2026990000`）与冻结留出集（`BLIND_SEED=2026880000`，`0/0` 种子 `2027380000`）种子物理隔离；每套件 `N=192` 对同种子严格配对（`meta32_all_elements` 为 32 支预设队伍簇 × 6 轮 = `192` 对），全部 27 个（策略臂 × 套件 × 道具模式）组合合计 **`5,184` 次整塔运行**；零 PyTorch 4 线程纯 CPU（`fp32`），开启 `strict_live_events=True` 与公开态防火墙。完整分桶表、Wilson CI、实机审计与复现命令见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

| 场景（`N=192` 同种子配对） | 策略臂（推理模式） | 毕业率 `grad` (`k/N`, `95% Wilson CI`) | 较原版 `v2.npz` | 必满 6 (`m6`) | 全解锁 (`unlk`) | 6 协奏 (`c1`) | 分层总分 (`R`) | 延迟 / `TO%` / 说明 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **光尘沙一图流 (5/15)** | `cadenza_v2_pure` (`greedy`) | 35.94% (`69/192`, `[29.49%, 42.94%]`) | 基线 | 40.10% | 45.31% | 93.23% | 186.82 | 5.34 ms / 0.00% TO |
| **光尘沙一图流 (5/15)** | `v2_ld_pure` (`greedy`) | 51.56% (`99/192`, `[44.53%, 58.53%]`) | +15.62pp | 52.08% | 61.46% | 99.48% | 197.33 | 10.68 ms / 0.00% TO |
| **光尘沙一图流 (5/15)** | `v4_ld_pure` (`greedy`) | 54.69% (`105/192`, `[47.62%, 61.57%]`) | +18.75pp | 54.69% | 65.62% | **100.00%** | 199.79 | 5.42 ms / Brier 0.2325 |
| **光尘沙一图流 (5/15)** | `v3_ld_500ms` (`search 500ms`) | 60.94% (`117/192`, `[53.89%, 67.56%]`) | +25.00pp | 61.46% | 72.92% | 99.48% | 203.12 | 299.5 ms / 29.52% TO |
| **光尘沙一图流 (5/15)** | **`v4_ld_tiny_500ms`（专精 500ms）** | **65.62%** (`126/192`, `[58.66%, 71.98%]`) | **+29.69pp** (`75/18`, `p=1.92e-09`) | **65.62%** | **76.56%** | **100.00%** | **206.32** | **42.2 ms (快 7.1×) / 0.00% TO** |
| **光尘沙一图流 (5/15)** | **`v4_ld_tiny_2ply_afk_2000ms`（挂机 2-Ply）** | **67.19%** (`129/192`, `[60.27%, 73.43%]`) | **+31.25pp** (`79/19`, `p=7.13e-10`) | **67.19%** | **77.60%** | **100.00%** | **207.06** | **469.6 ms / 0.21% TO** |
| **六属 32 队 (5/15)** | `cadenza_v2_pure` (`greedy`) | 26.04% (`50/192`, `[20.35%, 32.68%]`) | 基线 | 28.12% | 60.94% | 90.62% | 189.35 | 1.84 ms / 0.00% TO |
| **六属 32 队 (5/15)** | `v2_univ_pure` (`greedy`) | 28.65% (`55/192`, `[22.72%, 35.41%]`) | +2.60pp | 29.69% | 66.15% | 98.96% | 191.71 | 3.50 ms / 纯贪心基线更高 |
| **六属 32 队 (5/15)** | `v4_univ_pure` (`greedy`) | 25.00% (`48/192`, `[19.41%, 31.57%]`) | -1.04pp | 25.00% | 58.85% | **100.00%** | 189.30 | 3.60 ms / `-7` 差值全在 `m6=10` |
| **六属 32 队 (5/15)** | `v3_univ_500ms` (`search 500ms`) | 32.81% (`63/192`, `[26.57%, 39.73%]`) | +6.77pp | 33.33% | **71.35%** | 99.48% | 193.89 | 142.0 ms / 1.75% TO |
| **六属 32 队 (5/15)** | **`v4_univ_tiny_500ms`（通用默认 500ms）** | **34.90%** (`67/192`, `[28.51%, 41.87%]`) | **+8.85pp** (`32/15`, `p=0.0186`) | **34.90%** | 63.54% | **100.00%** | **193.95** | **33.3 ms (快 4.3×) / 0.00% TO** |
| **六属 32 队 (0/0 裸凹)** | `cadenza_v2_pure` / `v2_univ_pure` (`greedy`) | 1.04% (`2/192`) / 3.65% (`7/192`) | — / +2.60pp | 4.69% / 4.69% | 65.62% / 57.29% | 23.96% / 73.44% | 159.91 / 170.18 | 零道具纯贪心对照 |
| **六属 32 队 (0/0 裸凹)** | **`v4_univ_pure` (`greedy`)** | **4.69%** (`9/192`, `[2.49%, 8.67%]`) | **+3.65pp** (`9/2`, `p=0.0654`) | **6.25%** | 61.46% | **77.60%** | **172.33** | **3.62 ms / 零道具纯贪心最高** |
| **夜猫咪 50 潜 (5/15)** | `cadenza_v2_pure` / `v2_univ_pure` (`greedy`) | 8.85% (`17/192`) / 11.98% (`23/192`) | — / +3.12pp | 8.85% / 11.98% | 22.92% / 29.69% | 92.71% / 97.92% | 185.56 / 188.42 | Zero-Shot 纯贪心对照 |
| **夜猫咪 50 潜 (5/15)** | **`v4_univ_pure` (`greedy`)** | **13.54%** (`26/192`, `[9.41%, 19.10%]`) | **+4.69pp** (`24/15`, `p=0.1996`) | **13.54%** | **37.50%** | **99.48%** | **190.89** | **3.70 ms / Zero-Shot 纯贪心最高** |
| **夜猫咪 50 潜 (5/15)** | `v4_ld_pure` (`greedy`，反面警示) | 4.69% (`9/192`, `[2.49%, 8.67%]`) | -4.17pp (`7/15`) | 4.69% | 22.92% | **100.00%** | 185.00 | 单队权重严禁跨队使用 |

### 必满 6 数量（`must6`）跨队描述性分桶参考与等级供需机制

> **解读边界声明**：下表将 `meta32_all_elements` 的 32 支不同预设队伍按标为目标 `Lv6` 的张数（`must6`）分层汇总，属于**不同预设队伍之间的描述性分桶统计**（单比例 95% Wilson CI 未计入同队 6 轮簇内相关性），**不代表同一支队伍直接改低目标等级后的因果保证收益，本评测亦未衡量改盘后的实战战斗伤害变化**。

| 套件 / `must6` 分桶 | 队伍数 / 样本量 `N` | `5/15` 原版 `cadenza_v2_pure` (`k/N`, `95% CI`) | `5/15` 贪心 `v2_univ_pure` / `v4_univ_pure` | **`5/15` 默认主力 `v4_univ_tiny_500ms`** (`k/N`, `95% CI`, `unlk`) | `5/15` 2-Ply `v4_univ_tiny_2ply_afk_2000ms` | `0/0` 贪心 `cadenza_v2` / `v4_univ_pure` |
| --- | --- | --- | --- | --- | --- | --- |
| `meta32` · **`must6 = 10`**（`60` 级） | 3 队 (`9.38%`) / `N=18` | `10/18` = 55.56% (`[33.72%, 75.44%]`) | **77.78%** (`14/18`) / 38.89% (`7/18`) | **`14/18` = 77.78%** (`[54.79%, 91.00%]`, `unlk 83.33%`) | `11/18` = 61.11% (`[38.62%, 79.69%]`) | `0/18` (0.00%) / **`2/18` (11.11%)** |
| `meta32` · **`must6 = 11`**（`66` 级） | 7 队 (`21.88%`) / `N=42` | `20/42` = 47.62% (`[33.36%, 62.28%]`) | 52.38% (`22/42`) / 50.00% (`21/42`) | **`28/42` = 66.67%** (`[51.55%, 78.99%]`, `unlk 71.43%`) | `26/42` = 61.90% (`[46.81%, 75.00%]`) | `1/42` (2.38%) / **`5/42` (11.90%)** |
| `meta32` · **`must6 = 12`**（`72` 级） | 10 队 (`31.25%`) / `N=60` | `19/60` = 31.67% (`[21.31%, 44.23%]`) | 30.00% (`18/60`) / 30.00% (`18/60`) | **`20/60` = 33.33%** (`[22.73%, 45.94%]`, `unlk 65.00%`) | `20/60` = 33.33% (`[22.73%, 45.94%]`) | `1/60` (1.67%) / **`2/60` (3.33%)** |
| `meta32` · **`must6 = 13`**（`78` 级） | **12 队 (`37.50%`) / `N=72`** | `1/72` = 1.39% (`[0.25%, 7.46%]`) | 1.39% (`1/72`) / 2.78% (`2/72`) | **`5/72` = 6.94%** (`[3.00%, 15.25%]`, `unlk 52.78%`) | **`6/72` = 8.33%** (`[3.88%, 17.01%]`) | `0/72` (0.00%) / `0/72` (0.00%) |
| `meta32` · **合并桶 `10～12`** | **20 队 (`62.50%`) / `N=120`** | `49/120` = 40.83% (`[32.46%, 49.78%]`) | 45.00% (`54/120`) / 38.33% (`46/120`) | **`62/120` = 51.67%** (`[42.81%, 60.42%]`, `unlk 70.00%`) | `57/120` = 47.50% (`[38.78%, 56.37%]`) | `2/120` (1.67%) / **`9/120` (7.50%)** |
| `meta32` · **全集 `10～13` 汇总** | 32 队 (`100%`) / `N=192` | `50/192` = 26.04% (`[20.35%, 32.68%]`) | 28.65% (`55/192`) / 25.00% (`48/192`) | **`67/192` = 34.90%** (`[28.51%, 41.87%]`, `unlk 63.54%`) | `63/192` = 32.81% (`[26.57%, 39.73%]`) | `2/192` (1.04%) / **`9/192` (4.69%)** |
| `light_dust_guide` · **`must6 = 10`** | 单队 (`cap=68`) / `N=192` | `69/192` = 35.94% (`[29.49%, 42.94%]`) | `v2_ld` 51.56% / `v4_ld` 54.69% | **`v4_ld_tiny` `126/192` = 65.62%** (`[58.66%, 71.98%]`, `unlk 76.56%`) | **`v4_ld_2ply` `129/192` = 67.19%** | `2/192` (1.04%) / **`3/192` (1.56%)** |
| `light_dust_yemao_50` · **`must6 = 11`** | 单队 (`cap=80`, 主控 8 必满) / `N=192` | `17/192` = 8.85% (`[5.60%, 13.72%]`) | `v2_univ` 11.98% / **`v4_univ` 13.54%** (`26/192`, `[9.41%, 19.10%]`) | `—`（未跑搜索） | `—`（未跑搜索） | `0/192` (0.00%) / `0/192` (0.00%) |

#### 高 `must6` 与单主控集中预设的机制约束解剖

1. **`pot_eff`（目标截断有效级数）vs 真实总等级 `L` / 必满缺口 `D` / 非必满可拆供给 `S`**：
   - 20 层全塔战斗金币在实机 10/10 局与仿真中的常见观测封顶值为 `4,430` 币（基础 `4,180` + 最多 `5×50` 额外战斗币；单次额外 50 币触发概率上限为 `100/101`，并非 100% 恒等常数）。
   - 评测表中的 `pot_eff`（`mod_potential_effective = sum(min(target, modified_level))`）是**被预设目标 `target` 截断后的有效级数**（`target=0` 的非目标卡即使升到 `Lv6` 也不计入 `pot_eff`，但可提供最多 `5` 级拆级供给），**并非单局实际获取的总潜能级数 `L = sum(actual)`**。同种子回放核验显示：`light_dust_guide` 的 `pot_eff` 均值为 `63.33`，而真实总等级 **`L` 均值实达 `68.30`（`58～79`）**；`meta32` `v4_univ_tiny_500ms` 在 `must6=10/11/12/13` 四个桶的真实总等级 **`L` 均值分别为 `70.83 / 72.19 / 73.63 / 74.42`（全集范围 `60～82`）**，非必满可拆供给 **`S = sum_non_must6(max(actual - 1, 0))` 均值则从 `8.89` 递减至 `6.38 / 5.02 / 2.82`**。
   - 在 `meta32 (5/15)` 的 `must6=13`（`N=72`）桶中，`v4_univ_tiny_500ms` 共有 **`34` 局未全解锁**、**`33` 局已全解锁但未满级**、`5` 局硬毕业：这 `33` 局已解锁未满对局并非全部源于“总等级 `< 78`”，其中 **`25` 局属于必满缺口 `D = sum_must6(6 - actual) > 5`（超出臻藏 5 级预算上限）**，另有 **`8` 局属于 `D <= 5 但 S < D`（缺口已在 `2～5` 级预算内，且其中 7 局真实总等级 `L` 已达 `78～80` 级，但因每张已解锁非 `must6` 卡最低必须保留 `Lv1`，导致可拆供体 `S` 不足以覆盖缺口 `D`）**。
2. **`Lv0` 未解锁风险与 `lead_owned >= 6` 角色抽取权重降档**：
   - `臻藏之酿` 严禁将未获取的 `Lv0` 潜能解锁为 `Lv1`。在普通潜能页中，抽中主控的非指定条件概率为 $P(\text{lead}) = \frac{4w_1}{4w_1 + 3w_2 + 3w_3}$：当主控已持有普通潜能张数达到 **`lead_owned >= 6`**（注意区分于六协奏达标率 `c1`）时 $w_1 = 1$，实际命中主控概率随两名援护的持有张数动态变化（如两名援护各持 4 张时为 `4/124 = 3.23%`，援护均 ≥5 张后回升至 `4/10 = 40.00%`，实机观测到的 `6/271 = 2.21%` 为局内状态经验混合值）。
   - 当预设将 `8` 张必满 6 集中在主控一人身上（`light_dust_yemao_50`，`must6=11`）时，在**同一纯贪心策略 `v4_univ_pure`** 下，其毕业率（`26/192 = 13.54%`，`unlk = 37.50%`）显著低于 `meta32` `must6=11` 分桶在**同一纯贪心策略 `v4_univ_pure`** 下的 `21/42 = 50.00%`（`unlk = 66.67%`）。
3. **预设配置机制提示**：`meta32` 全集中有 `37.50%`（`12/32` 队，`72/192` 局）属于 `must6=13` 满配盘（常规合并桶 `must6=10～12` `N=120` 上 `v4_univ_tiny_500ms` 为 `62/120 = 51.67%`）。在游戏内设置预设时，标为 `Lv6` 的卡构成 T0 硬毕业门槛，而标为 `Lv1～Lv5` 的次选卡既不阻塞硬毕业判定，升至 `Lv2+` 后又可计入非必满可拆供给 `S` 为核心卡提供拆级余量。

---

## 模型下载矩阵（GitHub Releases v4.0.0）

大体积 `.npz` 权重与预编译动态库不提交至 Git 源码树，统一托管在 GitHub Releases（完整 **8 项 `SHA256SUMS.txt` 资产清单**与两阶段封账流程见 [docs/RELEASE_MANIFEST_v4.0.0.md](docs/RELEASE_MANIFEST_v4.0.0.md)；下表严格区分纯贪心 `greedy` 与在线搜索 `search` 表现，未评测搜索项标 `—`）：

| 类别 | 文件名 | 精确体积 | 完整 SHA256 | 纯贪心 `greedy`（无 DLL） | 在线搜索 `search`（配小网 & DLL） |
| --- | --- | ---: | --- | --- | --- |
| **通用主力主网** | `stella_universal_joint_v4.npz` | 36,445,706 B (34.76 MB) | `016c68f863ed65245a6833917d7d259c4f298363bc5ef6a36d139583888eec48` | `meta32 5/15`: `25.00%`<br>`meta32 0/0`: **`4.69%`**<br>`yemao_50 5/15`: **`13.54%`** | `v4_tiny_500ms` (`meta32 5/15`): **`34.90%`**<br>`0/0` & `yemao_50`: `—`（未跑搜索） |
| **通用滚演小网** | `stella_rollout_tiny_univ_v4.npz` | 2,246,194 B (2.14 MB) | `8c1071637890c19c3d1bc8bd6699b0cb1ccbfe6f7cc35c9b673a68af01868d7a` | — | 绑定 `universal`（Top-1 一致率 `92.01%`） |
| **单队专精主网** | `stella_light_dust_rsi_v4.npz` | 36,427,222 B (34.74 MB) | `7743a133cee9b95a34beb722a29a0315a49c167f64ea862355e2b7272b4ec28f` | `light_dust 5/15`: `54.69%`<br>`yemao_50 5/15`（反例）: `4.69%` | `500ms`: **`65.62%`**<br>`2-ply 2000ms`: **`67.19%`**（严禁跨队） |
| **单队滚演小网** | `stella_rollout_tiny_ld_v4.npz` | 2,246,182 B (2.14 MB) | `d8c06e9ba9ac06bdac09315de33b876cc714fafba2c75726365d75c38bb449fc` | — | 绑定 `light_dust_*`（Top-1 一致率 `93.91%`） |

---

## 快速开始

### 1. 安装零 PyTorch 推理与测试环境

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

推理、在线搜索、精确修补求解器与单元测试均**不依赖 PyTorch**（仅需 Python 3.10+ 与 `numpy`）。

### 2. 编译 C++17 原生融合引擎（含零 VEX 标量回退校验）

在 Windows（MSVC 开发者命令行）或 Linux（`g++`）下运行：

```bash
python scripts/build_native.py --target all --out-dir stellalab/csrc --compiler auto --verify-no-vex --strict-verify
```

- 编译脚本不会传入全局 `/arch:AVX2` 或 `-mavx2`，仅在 AVX2 热函数上启用局部指令集并经 `dumpbin` / `objdump` 校验标量路径 0 条 VEX/EVEX 指令。
- 不编译动态库亦可直接运行全部纯 NumPy 推理与评测，在线搜索会自动 fail-open 回退纯 NumPy。

### 3. 运行零 PyTorch CPU 单元测试

```bash
# Linux / macOS
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" pytest -q
```

```powershell
# Windows PowerShell
$env:OMP_NUM_THREADS="2"; $env:MKL_NUM_THREADS="2"; $env:TORCH_NUM_THREADS="2"; $env:CUDA_VISIBLE_DEVICES=""
pytest -q
```

- 零 PyTorch 环境下全部非训练测试均直接运行通过（0 失败，自动跳过可选 PyTorch 训练测试；未编译原生 DLL 时同时自动跳过原生 DLL 测试，不污染工作树）。

### 4. 打包自包含 `MaaStellaSora` 发布包

```bash
# CI Draft 模式：打包双自包含热插拔 zip + 双原生 DLL，生成前 4 项 SHA256SUMS.txt（跳过大权重）
python scripts/package_release.py --version v4.0.0 --dll-path stellalab/csrc/stella_sim_native.dll --fast-dll-path stellalab/csrc/stella_fast.dll --out-dir dist/release --skip-weights

# 封账模式：对已下载的 CI Draft 产物目录补齐校验 4 份官方 .npz，封账更新为完整 8 项 SHA256SUMS.txt 与 release_manifest.json
python scripts/package_release.py --version v4.0.0 --finalize-dir dist/release_finalize --exports-dir artifacts/exports

# 或在本地已同时备妥双 DLL 与 4 份官方 .npz 时一步完整打包 8 项资产
python scripts/package_release.py --version v4.0.0 --exports-dir artifacts/exports --dll-path stellalab/csrc/stella_sim_native.dll --fast-dll-path stellalab/csrc/stella_fast.dll --out-dir dist/release
```

### 5. 热插拔接入 `MaaStellaSora`

可使用内置的 `scripts/install_dropin.py` 一键完成 7 文件原版 `git:e649527` SHA256 预检、不可覆写时间戳备份（`backup_stock_<timestamp>`）、清理旧 `joint_engine/` 与逐字节校验回滚：

```bash
python scripts/install_dropin.py check    --maa-root <MaaStellaSora>
python scripts/install_dropin.py install  --maa-root <MaaStellaSora> --zip dist/release/stella-maa-dropin-v4.0.0-win-x64.zip
python scripts/install_dropin.py rollback --maa-root <MaaStellaSora>
```

面向仅下载 Release 压缩包用户的无仓库 PowerShell 安装/回滚脚本、档位配置与可观测性排障指南详见：[docs/MAA_DROPIN_GUIDE.md](docs/MAA_DROPIN_GUIDE.md)。

---

## 仓库目录结构

```text
.
├── stellalab/                      # 核心算法、特征、精确修补求解器、在线规划、训练/评测脚本与 C++17 原生引擎
│   ├── csrc/                       # C++17 源码（stella_sim_native.{hpp,cpp}、stella_nn_native.hpp、stella_fast.cpp）
│   └── _vendor/                    # 最小 MIT 运行时依赖（来源归属与少量路径适配详列于 THIRD_PARTY_NOTICES.md）
├── data/                           # 最小 MIT 静态规则 JSON（NoteRules.json 与 data/maa/*.json）
├── maa_dropin/                     # MaaStellaSora 零 PyTorch 适配层、终局修补顾问与参考配置
│   └── host_overlay/               # 7 个 MaaStellaSora 宿主集成覆盖文件（基于 MIT 基线 git:e649527，归属见 THIRD_PARTY_NOTICES.md）
├── scripts/
│   ├── build_native.py             # 跨平台 C++17 构建与零 VEX 标量回退反汇编校验脚本
│   ├── install_dropin.py           # MaaStellaSora 7 文件 e649527 SHA256 预检、时间戳备份安装与逐字节回滚工具
│   └── package_release.py          # 自包含热插拔 zip 打包、解压真机路径冒烟与 4/8 项 SHA256SUMS 封账脚本
├── tests/                          # 单元测试套件（零 PyTorch 即可运行，无须外部仓或预编译 DLL）
├── docs/                           # 完整配对评测报告、热插拔部署指南、Release Manifest 与上游反馈草案
├── .github/                        # CI 卫生/编译/测试工作流、Release 自动化与 Issue 模板
├── pyproject.toml                  # Python 包元数据与构建配置
├── requirements.txt                # 零 PyTorch 推理最小依赖（numpy）
├── requirements-dev.txt            # 测试与开发依赖（pytest 等）
├── LICENSE                         # MIT 许可证
├── THIRD_PARTY_NOTICES.md          # 第三方 MIT 版权声明与 63 个内嵌上游文件精确来源清单（release vs git）
└── SECURITY.md                     # 安全公告、SHA256 供应链校验与 fail-open 策略
```

> 源码树不包含任何 `.dll`/`.so`/`.npz`/`.pt`/`.sqlite3` 二进制文件，亦不包含本地专用云端编排脚本。

---

## 文档导航

- [docs/BENCHMARKS.md](docs/BENCHMARKS.md)：冻结留出集、同种子配对评测报告（27 臂组合、`5,184` 次整塔运行，`L/D/S` 精确拆解）、国服 2.0.0 实机 10 局对照审计、6 条消融与工程经验及复现 CLI。
- [docs/MAA_DROPIN_GUIDE.md](docs/MAA_DROPIN_GUIDE.md)：`MaaStellaSora` 零 PyTorch 自包含热插拔指南（7 文件原版 SHA256 预检、独立时间戳备份、四档模型与 `greedy/search` 对照、可观测性遥测、`STELLA_ONLINE_SEARCH=0` 熔断与校验回滚）。
- [docs/RELEASE_MANIFEST_v4.0.0.md](docs/RELEASE_MANIFEST_v4.0.0.md)：`v4.0.0` 完整 8 项发行资产 SHA256 权威清单与两阶段封账发版步骤。
- [docs/UPSTREAM_FEEDBACK_DRAFTS.md](docs/UPSTREAM_FEEDBACK_DRAFTS.md)：面向 `StellaSora-Tower-Research` 与 `MaaStellaSora` 上游仓库的研究讨论与低侵入扩展接口草案。

---

## 致谢与许可

- 本项目的基础纯潜能价值核（`Cadenza-II.pt`，SHA256 `083f54d5408fe4d13d67e3d7c225ffa8db6a2555b88486e2d7f73c4855f64de4`）及星塔规则规格源自 [dango636/StellaSora-Tower-Research](https://github.com/dango636/StellaSora-Tower-Research)（MIT License）。
- 实机自动化接口与部署适配参考自 [MaaStellaSora/MaaStellaSora](https://github.com/MaaStellaSora/MaaStellaSora)（MIT License，基线 `git:e649527`）。
- 本仓库代码遵循 [LICENSE](LICENSE)（MIT License），第三方声明与上游归属清单见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- **免责声明**：本项目为面向《星塔旅人》星塔玩法的社区开源决策算法研究与离线工具，与游戏官方无任何关联；使用时请遵守游戏服务条款与相关自动化社区合规准则。
