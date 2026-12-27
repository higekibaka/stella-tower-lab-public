# Stella Tower Lab

《星塔旅人》（*Stella Sora*）爬塔决策模型、C++17 在线搜索与结算调级工具存档。

项目基于 [dango636/StellaSora-Tower-Research](https://github.com/dango636/StellaSora-Tower-Research) 开源的 `Cadenza-II`（MIT，4.90M 纯潜能价值核）热启动，支持国服 2.0.0 的「臻藏之酿（`0/5`）」和「万籁之音（`0/15`）」四档道具预算切换，运行与评测均不依赖 PyTorch。打完一局结算时，还会输出一份可直接照着调的中文「臻藏之酿 + 万籁之音」修补清单。

> [!WARNING]
> **版本兼容性**：这里的 `maa_dropin/host_overlay` 覆盖包和 Release 里的压缩包只适配**旧版 `MaaStellaSora v1.10.2`（`git:e649527`）**。上游 `v1.13.0+`（及 PR `#159` `one.npz`）已经原生内置潜能＋协奏联合模型并重写了相关模块，**别把这里的覆盖包安装到 `v1.13.0+` 上**（`scripts/install_dropin.py` 会按哈希自动拦住）。本仓库现在主要用作 `v4.0.0` 的研究归档、修补算法参考和评测复现库；面向 `v1.13.0+` 的后续贡献见 [Issue #162 草案](docs/UPSTREAM_FEEDBACK_DRAFTS.md)。

---

## 先说几个实测结论

- **要看清纯贪心和开搜索的区别**：在留出集同种子配对评测（六属 32 队 `meta32`，`5/15`，32 队 × 6 轮 = `192` 对）上，`v4_univ` 不开搜索直接跑纯 NumPy 贪心是 `48/192 = 25.00%`——比上一版联合贪心 `v2_univ_pure`（`55/192 = 28.65%`）少的 7 局**全在 `must6=10` 小桶**（`14/18 → 7/18`），其余 `174` 局（`must6=11～13`）两者都是 `41/174 = 23.56%`。如果环境不能加载 DLL、只能跑纯贪心，`meta32 (5/15)` 上 `v2_univ_pure` 仍是更高的纯贪心基线；`v4_univ_pure` 纯贪心的优势在 `c1=100%`、`0/0` 零道具（`9/192 = 4.69%`）和 Zero-Shot 夜猫咪 50 潜（`26/192 = 13.54%`）。配上 `0.55M` 滚演小网与 `f20_exact` 末店精确求解（`v4_univ_tiny_500ms`）后，成绩升到 **`67/192 = 34.90%`**（比原版 `cadenza_v2_pure` `50/192 = 26.04%` 高 **`+8.85pp`**，`32W/15L`，双尾 McNemar `p=0.0186`；比上一代搜索 `v3_univ_500ms` 高 `+2.08pp`，`p=0.6718` 统计上不显著，但平均延迟快 `4.3×` 且不再触发提前退出）。
- **单队权重别跨队用**：`light_dust_special` / `light_dust_afk`（`stella_light_dust_rsi_v4.npz`）只针对光尘沙一图流训练，换到夜猫咪 50 潜上纯贪心会掉到 `9/192 = 4.69%`。多队日常场景请始终用 `universal`。
- **实机只测过国服**：全部实机核对和联调都在**国服 2.0.0 Windows x64 客户端**完成，**日服（JP）还没测过**。

---

## 主要做了什么

- **联合价值网络与机制特征（v4）**：冻结原版 `Cadenza-II` 4.90M 纯潜能核，外加约 4.19M 的 FiLM 条件化残差头。特征升到 `172/88` 维（向下兼容 v1 `148/68` 与 v2 `160/80`），用 Sigmoid 门控区分早期解锁与后期冲满 6，并显式输入主控持有张数 `lead_owned >= 6` 降权、剩余补货数和 `Lv0` 必满 6 风险。
- **`0.55M` 滚演小网 + `f20_exact` 末店穷举**：根节点保留完整 `8.9M` 主网打分并强制保送 `Lv0` 必满 6 候选；第 19～20 层深层滚演改用 `2.14 MB`（557,349 参数）的小网 `RolloutTinyNet`（纯 CPU 提速 **`12.63×`**，软预算 `500 ms`，`f20_exact` 上限 `max_states=20,000`）。第 20 层低币且无补货的最后一家商店直接按期望分层总分 `R`（`ValTuple = (q_reward, p_grad, p_must6, p_c1)` 字典序）做 Expectimax 精确求解；在线搜索不再介入 `EVENT` 阶段。
- **C++17 原生引擎（ABI v3）与自动回退**：`stella_sim_native.dll` 把整塔模拟、终局精确修补和 AVX2+FMA 前向打包到一起。运行时按 `CPUID + OS XSAVE` 分发，标量回退路径不含任何 VEX/EVEX 指令。缺失 DLL 时自动回退纯 NumPy 贪心，主秘纹没认全时标记 `unknown` 并回退纯潜能评分，同时暴露 `actual_backend / fallback_reason / tiny_loaded / dll_loaded / search_configured / search_ready` 方便排查。
- **对齐国服 2.0.0 事件界面与四档道具**：默认开启 `strict_live_events=True`，去掉实机根本没有的 `SKIP_EVENT` 选项；同一套 `.npz` 权重按 `pot_budget ∈ {0, 5}`、`note_budget ∈ {0, 15}` 动态切换打法，并在结算日志打印中文修补清单。

---

## 评测成绩速览

开发集（`DEV_SEED=2026970000` / `2026990000`）和留出评测集（`BLIND_SEED=2026880000`，`0/0` 用 `2027380000`）种子完全分开。每套评测 `N=192` 对同种子配对（`meta32_all_elements` 为 32 支预设队 × 6 轮），27 个（策略 × 套件 × 道具模式）组合合计 **`5,184` 次整塔运行**。统一在纯 CPU 4 线程（`fp32`、无 PyTorch、开启 `strict_live_events=True`、只读公开状态）下完成。

完整的 Wilson 置信区间、成对 `W/L`、McNemar `p` 值、10 局实机核对和复现命令见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

| 场景（`N=192` 配对） | 策略（模式） | 毕业率 `grad`（`k/N`） | 较原版 `v2.npz` | 必满 6 (`m6`) | 全解锁 (`unlk`) | 6 协奏 (`c1`) | 总分 `R` | 平均延迟 / 提前退出 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 光尘沙一图流 (`5/15`) | `cadenza_v2_pure`（贪心） | 35.94% (`69/192`) | 基线 | 40.10% | 45.31% | 93.23% | 186.82 | 5.34 ms / 0.00% |
| 光尘沙一图流 (`5/15`) | `v2_ld_pure`（贪心） | 51.56% (`99/192`) | +15.62pp | 52.08% | 61.46% | 99.48% | 197.33 | 10.68 ms / 0.00% |
| 光尘沙一图流 (`5/15`) | `v4_ld_pure`（贪心） | 54.69% (`105/192`) | +18.75pp | 54.69% | 65.62% | **100.00%** | 199.79 | 5.42 ms / 0.00% |
| 光尘沙一图流 (`5/15`) | `v3_ld_500ms`（搜索 500ms） | 60.94% (`117/192`) | +25.00pp | 61.46% | 72.92% | 99.48% | 203.12 | 299.5 ms / 29.52% |
| 光尘沙一图流 (`5/15`) | **`v4_ld_tiny_500ms`（专精 500ms）** | **65.62%** (`126/192`) | **+29.69pp** (`p=1.92e-09`) | **65.62%** | **76.56%** | **100.00%** | **206.32** | **42.2 ms / 0.00%** |
| 光尘沙一图流 (`5/15`) | **`v4_ld_tiny_2ply_afk_2000ms`（2-Ply）** | **67.19%** (`129/192`) | **+31.25pp** (`p=7.13e-10`) | **67.19%** | **77.60%** | **100.00%** | **207.06** | 469.6 ms / 0.21% |
| 六属 32 队 (`5/15`) | `cadenza_v2_pure`（贪心） | 26.04% (`50/192`) | 基线 | 28.12% | 60.94% | 90.62% | 189.35 | 1.84 ms / 0.00% |
| 六属 32 队 (`5/15`) | `v2_univ_pure`（贪心） | 28.65% (`55/192`) | +2.60pp | 29.69% | 66.15% | 98.96% | 191.71 | 3.50 ms / 0.00% |
| 六属 32 队 (`5/15`) | `v4_univ_pure`（贪心） | 25.00% (`48/192`) | -1.04pp | 25.00% | 58.85% | **100.00%** | 189.30 | 3.60 ms / 0.00% |
| 六属 32 队 (`5/15`) | `v3_univ_500ms`（搜索 500ms） | 32.81% (`63/192`) | +6.77pp | 33.33% | **71.35%** | 99.48% | 193.89 | 142.0 ms / 1.75% |
| 六属 32 队 (`5/15`) | **`v4_univ_tiny_500ms`（默认 500ms）** | **34.90%** (`67/192`) | **+8.85pp** (`p=0.0186`) | **34.90%** | 63.54% | **100.00%** | **193.95** | **33.3 ms / 0.00%** |
| 六属 32 队 (`0/0`) | `cadenza_v2_pure` / `v2_univ_pure`（贪心） | 1.04% (`2/192`) / 3.65% (`7/192`) | — / +2.60pp | 4.69% / 4.69% | 65.62% / 57.29% | 23.96% / 73.44% | 159.91 / 170.18 | 1.90 / 3.45 ms |
| 六属 32 队 (`0/0`) | **`v4_univ_pure`（贪心）** | **4.69%** (`9/192`) | **+3.65pp** (`p=0.0654`) | **6.25%** | 61.46% | **77.60%** | **172.33** | 3.62 ms / 0.00% |
| 夜猫咪 50 潜 (`5/15`) | `cadenza_v2_pure` / `v2_univ_pure`（贪心） | 8.85% (`17/192`) / 11.98% (`23/192`) | — / +3.12pp | 8.85% / 11.98% | 22.92% / 29.69% | 92.71% / 97.92% | 185.56 / 188.42 | 1.89 / 3.57 ms |
| 夜猫咪 50 潜 (`5/15`) | **`v4_univ_pure`（贪心）** | **13.54%** (`26/192`) | **+4.69pp** (`p=0.1996`) | **13.54%** | **37.50%** | **99.48%** | **190.89** | 3.70 ms / 0.00% |
| 夜猫咪 50 潜 (`5/15`) | `v4_ld_pure`（单队反例） | 4.69% (`9/192`) | -4.17pp | 4.69% | 22.92% | **100.00%** | 185.00 | 3.93 ms / 0.00% |

### 为什么标了 13 张 6 级的队伍很难毕业？（`must6` 分桶与 `L/D/S` 守恒）

下面按预设里标为 `Lv6` 的张数（`must6`）拆开看 `meta32 (5/15)` 里的 32 支不同队伍（这只是跨队描述统计，不代表同一支队改低目标等级就一定能按这个比例涨）：

| `must6`（硬需求级数） | 队伍数 / `N` | 原版 `cadenza_v2_pure` | 默认搜索 `v4_univ_tiny_500ms` | 真实总等级 `L` 均值 | 可拆供给 `S` 均值 |
| --- | --- | ---: | ---: | ---: | ---: |
| `must6 = 10`（60 级） | 3 队 / `N=18` | `10/18` (55.56%) | **`14/18` (77.78%)** | `70.83` | `8.89` |
| `must6 = 11`（66 级） | 7 队 / `N=42` | `20/42` (47.62%) | **`28/42` (66.67%)** | `72.19` | `6.38` |
| `must6 = 12`（72 级） | 10 队 / `N=60` | `19/60` (31.67%) | **`20/60` (33.33%)** | `73.63` | `5.02` |
| `must6 = 13`（78 级） | 12 队 / `N=72` | `1/72` (1.39%) | **`5/72` (6.94%)**（2-Ply `6/72`） | `74.42` | `2.82` |
| **合并 `10～12`** | 20 队 / `N=120` | `49/120` (40.83%) | **`62/120` (51.67%)** | — | — |

几个容易忽略的机制细节（完整推导和各桶明细见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md) §2.5）：
1. **看有效级数 `pot_eff` 容易误判总等级**：`pot_eff` 把非目标卡截断成 0 了，但实际拿到手的非目标卡能拆级。比如光尘沙一图流 `pot_eff` 均值只有 `63.33`，真实总等级 `L = sum(actual)` 均值其实有 `68.30`（`58～79`），可拆供给 `S` 均值 `7.49`。
2. **`must6=13` 的 72 局里为什么只毕业 5 局**：`v4_univ_tiny_500ms` 中 `34` 局没全解锁、`33` 局全解锁了但没升满 6。因为「臻藏之酿」只能把非必满卡最低拆到 `Lv1`，这 33 局里有 **`25` 局缺口 `D > 5`**（超过 5 点预算），还有 **`8` 局 `D <= 5` 但可拆供给 `S < D`**——其中 7 局总等级 `L` 已经到了 `78～80` 级，依然被杂牌的 `Lv1` 底线卡死（也就是供体余量 $S - D = L - B - 6m < 0$，详见评测报告）。
3. **主控拿满 6 张后抽取权重会大降**：当主控已有普通潜能张数 `lead_owned >= 6`（注意不是六协奏 `c1`），权重 `w1` 降为 `1`，抽中主控的概率 $4w_1/(4w_1+3w_2+3w_3)$ 会随两名援护的持有张数波动（比如两援护各 4 张时只有 `4/124 = 3.23%`，等他们都 ≥5 张才回到 `4/10 = 40.00%`）。所以像夜猫咪 50 潜那样把 8 张必满全堆在主控身上时，同为纯贪心 `v4_univ_pure`，毕业率也只有 `26/192 = 13.54%`，远低于 `meta32` 的 `must6=11` 分桶（`21/42 = 50.00%`）。

---

## 权重下载（GitHub Releases `v4.0.0`）

大体积 `.npz` 和编译好的 `.dll` 都不进 Git 仓库，统一放在 [Releases `v4.0.0`](https://github.com/higekibaka/stella-tower-lab-public/releases/tag/v4.0.0)。完整 10 个文件列表和校验说明见 [docs/RELEASE_MANIFEST_v4.0.0.md](docs/RELEASE_MANIFEST_v4.0.0.md)。

| 用途 | 文件名 | 大小 | SHA256 | 纯贪心 | 在线搜索（配小网 & DLL） |
| --- | --- | ---: | --- | --- | --- |
| 通用主网 | `stella_universal_joint_v4.npz` | 36,445,706 B (34.76 MB) | `016c68f863ed65245a6833917d7d259c4f298363bc5ef6a36d139583888eec48` | `meta32 5/15`: `25.00%`<br>`0/0`: **`4.69%`**<br>`yemao_50`: **`13.54%`** | `500ms`: **`34.90%`**<br>`0/0` 与 `yemao_50`: 未跑搜索 |
| 通用滚演小网 | `stella_rollout_tiny_univ_v4.npz` | 2,246,194 B (2.14 MB) | `8c1071637890c19c3d1bc8bd6699b0cb1ccbfe6f7cc35c9b673a68af01868d7a` | — | 配套 `universal`（Top-1 一致率 `92.01%`） |
| 光尘沙专精主网 | `stella_light_dust_rsi_v4.npz` | 36,427,222 B (34.74 MB) | `7743a133cee9b95a34beb722a29a0315a49c167f64ea862355e2b7272b4ec28f` | `light_dust`: `54.69%`<br>`yemao_50`: `4.69%` | `500ms`: **`65.62%`**<br>`2-ply 2000ms`: **`67.19%`**（勿跨队） |
| 光尘沙滚演小网 | `stella_rollout_tiny_ld_v4.npz` | 2,246,182 B (2.14 MB) | `d8c06e9ba9ac06bdac09315de33b876cc714fafba2c75726365d75c38bb449fc` | — | 配套 `light_dust_*`（Top-1 一致率 `93.91%`） |

---

## 快速上手

### 1. 安装依赖（无需 PyTorch）

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

只需 Python 3.10+ 和 `numpy`。

### 2. 编译 C++17 原生引擎（可选）

在 Windows（MSVC 开发者命令行）或 Linux（`g++`）下运行：

```bash
python scripts/build_native.py --target all --out-dir stellalab/csrc --compiler auto --verify-no-vex --strict-verify
```

脚本不会开全局 AVX2，只在热点函数上局部开启，并用 `dumpbin` / `objdump` 检查标量回退路径没有 VEX/EVEX 指令。不编译也可以直接跑纯 NumPy 推理和测试，搜索会自动回退。

### 3. 跑单元测试

```bash
# Linux / macOS
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" pytest -q
```

```powershell
# Windows PowerShell
$env:OMP_NUM_THREADS="2"; $env:MKL_NUM_THREADS="2"; $env:TORCH_NUM_THREADS="2"; $env:CUDA_VISIBLE_DEVICES=""
pytest -q
```

没装 PyTorch 或没编译 DLL 时，相关测试会自动跳过，其余测试全绿。

### 4. 打包发布或装入旧版 `MaaStellaSora v1.10.2`

```bash
# 打包（跳过大权重，生成前 4 项校验）
python scripts/package_release.py --version v4.0.0 --dll-path stellalab/csrc/stella_sim_native.dll --fast-dll-path stellalab/csrc/stella_fast.dll --out-dir dist/release --skip-weights

# 补齐 4 份官方 .npz 并更新为完整的 8 项校验清单
python scripts/package_release.py --version v4.0.0 --finalize-dir dist/release_finalize --exports-dir artifacts/exports

# 本地已备妥双 DLL 和 4 份官方 .npz 时，也可以一步打包全部 8 项资产
python scripts/package_release.py --version v4.0.0 --exports-dir artifacts/exports --dll-path stellalab/csrc/stella_sim_native.dll --fast-dll-path stellalab/csrc/stella_fast.dll --out-dir dist/release
```

如果你还在用旧版 **`MaaStellaSora v1.10.2`（`git:e649527`）**，可以用自带脚本做哈希预检、带时间戳备份、安装和还原：

```bash
python scripts/install_dropin.py check    --maa-root <MaaStellaSora>
python scripts/install_dropin.py install  --maa-root <MaaStellaSora> --zip dist/release/stella-maa-dropin-v4.0.0-win-x64.zip
python scripts/install_dropin.py rollback --maa-root <MaaStellaSora>
```

只下载了 Release 压缩包、没克隆仓库时可用的 PowerShell 脚本和排障说明见 [docs/MAA_DROPIN_GUIDE.md](docs/MAA_DROPIN_GUIDE.md)。

---

## 目录结构

```text
.
├── stellalab/              # 特征、修补求解器、在线搜索、训练/评测脚本与 C++17 源码
│   ├── csrc/               # stella_sim_native.{hpp,cpp}、stella_nn_native.hpp、stella_fast.cpp
│   └── _vendor/            # 最小 MIT 运行时依赖（来源见 THIRD_PARTY_NOTICES.md）
├── data/                   # 静态规则 JSON（NoteRules.json 与 data/maa/*.json）
├── maa_dropin/             # MaaStellaSora 零 PyTorch 适配层、参考配置与结算顾问
│   └── host_overlay/       # 针对旧版 MaaStellaSora git:e649527 的 7 个覆盖文件
├── scripts/                # build_native.py / install_dropin.py / package_release.py
├── tests/                  # 单元测试（无需 PyTorch / DLL）
├── docs/                   # 评测报告、旧版安装指南、发版清单、上游讨论草案
├── .github/                # CI、Release 工作流与 Issue 模板
├── LICENSE                 # MIT
├── THIRD_PARTY_NOTICES.md  # 第三方来源与许可清单
└── SECURITY.md             # 校验与安全说明
```

仓库源码里不包含任何 `.dll`/`.so`/`.npz`/`.pt`/`.sqlite3` 二进制文件。

---

## 文档索引

- [docs/BENCHMARKS.md](docs/BENCHMARKS.md)：完整 27 臂、`5,184` 次运行评测表、`L/D/S` 守恒推导、10 局实机核对与复现命令。
- [docs/MAA_DROPIN_GUIDE.md](docs/MAA_DROPIN_GUIDE.md)：旧版 `MaaStellaSora v1.10.2` 安装、档位切换、可观测性字段与还原脚本。
- [docs/RELEASE_MANIFEST_v4.0.0.md](docs/RELEASE_MANIFEST_v4.0.0.md)：`v4.0.0` 全部发行文件与校验清单。
- [docs/UPSTREAM_FEEDBACK_DRAFTS.md](docs/UPSTREAM_FEEDBACK_DRAFTS.md)：发给 `MaaStellaSora` 上游的 `#162` 贡献咨询存档。

---

## 致谢与许可

- 基础纯潜能价值核（`Cadenza-II.pt`，SHA256 `083f54d5408fe4d13d67e3d7c225ffa8db6a2555b88486e2d7f73c4855f64de4`）和星塔规则来自 [dango636/StellaSora-Tower-Research](https://github.com/dango636/StellaSora-Tower-Research)（MIT）。
- 实机接口参考自 [MaaStellaSora/MaaStellaSora](https://github.com/MaaStellaSora/MaaStellaSora)（MIT，基线 `git:e649527`）。
- 本仓库遵循 [LICENSE](LICENSE)（MIT），第三方声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- 本项目是玩家社区的开源研究与离线辅助工具，与游戏官方无关；使用时请遵守游戏服务条款。
