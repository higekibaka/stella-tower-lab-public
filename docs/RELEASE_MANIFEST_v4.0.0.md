# Release Manifest — `v4.0.0`

本清单记录 **Stella Tower Lab `v4.0.0`** 的全部 GitHub Release 发行资产、精确字节数、64 位 SHA256 校验和、推理模式（`greedy` vs `search`）对应成绩矩阵及标准两阶段封账发版流程。

> [!NOTE]
> 大体积 `.npz` 模型权重与编译后的 `.dll` / `.so` 二进制文件**均不纳入 Git 源码仓库**。正式公开版 Release 固定包含 **8 项受 `SHA256SUMS.txt` 校验的资产条目**（2 个自包含热插拔 `.zip` + 2 个独立 `.dll` + 4 份冻结 `.npz` 权重 = **`SHA256SUMS.txt` 共 8 行**），另附 `SHA256SUMS.txt` 与 `release_manifest.json` 两份校验元数据文件：
> 1. **CI Draft 阶段（`--skip-weights`）**：`.github/workflows/release.yml` 在干净的 `windows-latest` Runner 上编译双 DLL 并打包双 ZIP，产出前 **4 项**哈希校验条目（2 ZIP + 2 DLL，`sha256sums_entries = 4`）。
> 2. **权重补齐与封账阶段**：维护者校验并上传 4 份冻结 `.npz` 权重，将 `SHA256SUMS.txt` 与 `release_manifest.json` 同步更新封账至完整 **8 项**（`skip_weights = false`，`sha256sums_entries = 8`）后再取消草稿正式发布。

---

## 1. Release `v4.0.0` 完整资产清单（8 项哈希校验资产 + 2 份清单元数据）

### 1.1 官方冻结模型权重（4 份 `.npz`，纯 NumPy 零 PyTorch）

| 文件名 | 精确体积 | 完整 64 位 SHA256 | 绑定档位与职责说明 |
| --- | ---: | --- | --- |
| `stella_universal_joint_v4.npz` | 36,445,706 B (34.76 MB) | `016c68f863ed65245a6833917d7d259c4f298363bc5ef6a36d139583888eec48` | **通用默认主力主网（`universal`）**：`172/88` 双阶段门控头，适用全属性任意配队（各推理模式表现见下方 §1.1.1 分列表） |
| `stella_rollout_tiny_univ_v4.npz` | 2,246,194 B (2.14 MB) | `8c1071637890c19c3d1bc8bd6699b0cb1ccbfe6f7cc35c9b673a68af01868d7a` | **通用 `0.55M` L3 常驻滚演小网**（557,349 参数，验证集 Top-1 一致率 `92.01%`，供 `universal` 的 `native_tiny` 在线搜索使用） |
| `stella_light_dust_rsi_v4.npz` | 36,427,222 B (34.74 MB) | `7743a133cee9b95a34beb722a29a0315a49c167f64ea862355e2b7272b4ec28f` | **光尘沙单队专精主网（`light_dust_special` / `light_dust_afk`）**：仅面向光尘沙一图流（`cap=68`）；**严禁作为多队默认权重**（跨队纯贪心在 `yemao_50` 跌至 `4.69%`） |
| `stella_rollout_tiny_ld_v4.npz` | 2,246,182 B (2.14 MB) | `d8c06e9ba9ac06bdac09315de33b876cc714fafba2c75726365d75c38bb449fc` | **光尘沙 `0.55M` L3 常驻滚演小网**（557,349 参数，验证集 Top-1 一致率 `93.91%`，供 `light_dust_special` / `light_dust_afk` 在线搜索使用） |

#### 1.1.1 权重 × 推理模式（`greedy` vs `search`）冻结留出集配对表现对照

评测口径：冻结留出集、同种子配对评测（`BLIND_SEED=2026880000`、`0/0` 种子 `2027380000`，每套件 `N=192` 对，27 臂组合共 `5,184` 次整塔运行）。`search (500ms)` 指配合对应 `0.55M` 小网与 C++17 `stella_sim_native.dll` 的 `v4_tiny_500ms` 档（`500 ms` 为软时间预算 + `f20_exact` 状态数上限 `max_states=20,000`）；未在该套件/道具模式下评测在线搜索的单元格统一标为 `—`（严禁将纯贪心成绩混标为在线搜索成绩）：

| 主网权重（档位） | 评测套件（道具模式，`N=192`） | 纯贪心 `greedy`（无 DLL / `pure-py`） | 在线搜索 `search (500ms)`（+ 对应小网 & DLL） | 在线搜索 `search (2-ply 2000ms)`（+ 对应小网 & DLL） |
| --- | --- | ---: | ---: | ---: |
| `stella_universal_joint_v4.npz` (`universal`) | `meta32_all_elements` (`5/15`，32 队簇) | `48/192 = 25.00%` | **`67/192 = 34.90%`** | `63/192 = 32.81%` |
| `stella_universal_joint_v4.npz` (`universal`) | `meta32_all_elements` (`0/0` 零道具) | **`9/192 = 4.69%`** | `—`（未评测搜索） | `—`（未评测搜索） |
| `stella_universal_joint_v4.npz` (`universal`) | `light_dust_yemao_50` (`5/15` Zero-Shot) | **`26/192 = 13.54%`** | `—`（未评测搜索） | `—`（未评测搜索） |
| `stella_universal_joint_v4.npz` (`universal`) | `light_dust_guide` (`0/0` 零道具) | `3/192 = 1.56%` | `—`（未评测搜索） | `—`（未评测搜索） |
| `stella_light_dust_rsi_v4.npz` (`light_dust_*`) | `light_dust_guide` (`5/15` 单队专精) | `105/192 = 54.69%` | **`126/192 = 65.62%`** | **`129/192 = 67.19%`** |
| `stella_light_dust_rsi_v4.npz` (`light_dust_*`) | `light_dust_yemao_50` (`5/15` 跨队反例) | `9/192 = 4.69%` | `—`（未评测搜索） | `—`（未评测搜索） |

### 1.2 CI 构建的二进制包与独立动态库（4 项校验资产 + 2 份元数据文件）

以下资产由 `.github/workflows/release.yml` 在 `windows-latest` 上执行 `scripts/build_native.py --target all --verify-no-vex --strict-verify` 与 `scripts/package_release.py` 构建，并在打包阶段对解压后的两个 `.zip` 实跑宿主激活与 `native_tiny` / `f20_exact` / 零 DLL 回退冒烟测试：

| 文件名 | 资产分类 | 内容说明 | `SHA256SUMS.txt` 条目 |
| --- | --- | --- | --- |
| `stella-maa-dropin-v4.0.0-win-x64.zip` | 热插拔包 (`#1/8`) | Windows x64 `MaaStellaSora` 零 PyTorch 自包含热插拔包（共 `23` 项：自包含 `joint_engine/*` + CI 编译 `stella_sim_native.dll` + 基于 `MaaStellaSora` `git:e649527` 的 7 个宿主覆盖文件 + `README_zh.md`/`LICENSE`/`THIRD_PARTY_NOTICES.md`，不含 `.npz` 权重） | 第 1～4 项（CI Draft 生成，封账保留） |
| `stella-maa-dropin-v4.0.0-pure-py.zip` | 热插拔包 (`#2/8`) | 纯 Python/NumPy 自包含热插拔包（共 `22` 项：自包含 `joint_engine/*` + 7 个宿主覆盖文件 + `README_zh.md`/`LICENSE`/`THIRD_PARTY_NOTICES.md`，不含 `.dll` 与 `.npz` 权重） | 第 1～4 项（CI Draft 生成，封账保留） |
| `stella_sim_native.dll` | 独立动态库 (`#3/8`) | Windows x64 C++17 ABI v3 整塔原生模拟与 `8.9M`/`0.55M` 融合前向动态库（标量回退路径经 `dumpbin` 严格校验 0 条 VEX/EVEX 指令；评测参考构建 `398,336 B`，SHA256 `5f84f211f8a36e077fa93d0a40db1e77ec809aa054e8833cc00ad7be15295bfe`） | 第 1～4 项（CI Draft 生成，封账保留） |
| `stella_fast.dll` | 独立动态库 (`#4/8`) | Windows x64 C++17 特征编码与终局精确修补加速动态库（标量回退路径同样经 0 VEX/EVEX 校验，供离线模拟与批量评测加速使用） | 第 1～4 项（CI Draft 生成，封账保留） |
| `SHA256SUMS.txt` | 校验清单元数据 | 权威 SHA256 校验总表：CI Draft 阶段（`--skip-weights`）含前 **4 行**（2 ZIP + 2 DLL）；正式发布封账后含完整 **8 行**（2 ZIP + 2 DLL + 4 NPZ） | 元数据文件本身 |
| `release_manifest.json` | 机器可读元数据 | 记录归档文件列表、宿主激活冒烟摘要、双 DLL 哈希、4 份 `.npz` 校验状态及 `sha256sums_entries`（Draft 为 `4`，正式封账为 `8`） | 元数据文件本身 |

### 1.3 可选历史参考权重（纯贪心对照用，非 `v4.0.0` Release 资产）

若下游环境禁止加载 C++ 动态库、仅运行纯 NumPy 贪心，且优先关注 `meta32_all_elements (5/15)` 贪心毕业率（`v2_univ_pure` `55/192 = 28.65%` vs `v4_univ_pure` `48/192 = 25.00%`），在复现实验中的历史对照权重信息如下：

| 文件名 | 精确体积 | 完整 64 位 SHA256 | 用途 |
| --- | ---: | --- | --- |
| `stella_universal_joint_v2.npz` | 35,693,370 B (34.04 MB) | `b98b671d6aacd74cfd57e9f98188b8b95a05f0e8a04782039506f6677c010867` | `v2_univ_pure` / `v3_univ_500ms` 历史对照权重 |
| `stella_light_dust_rsi_v2.npz` | 35,692,218 B (34.04 MB) | `cdeb7f5c015c316626eee1d5fa53287a47d5fac4f077d015ce6b9b02cc59b2e4` | `v2_ld_pure` / `v3_ld_500ms` 历史对照权重 |

> 上游原版纯潜能基线参考：`Cadenza-II.pt`（SHA256 `083f54d5408fe4d13d67e3d7c225ffa8db6a2555b88486e2d7f73c4855f64de4`），`MaaStellaSora` 导出 `v2.npz`（`18,204,152 B`，SHA256 `fddfdad9b82757e1c4f7bff367d2597517e0b4bfbe5b72332465719c9904d4dd`）。

---

## 2. 分步发版与 8 项资产封账检查表（Release Checklist）

### 步骤 1：发版前本地洁净度与打包演练

- [ ] 确认工作树干净，无任何 `.dll` / `.so` / `.npz` / `.pt` / `.sqlite3` 二进制文件混入源码树。
- [ ] 确认全仓库无任何本地私有路径残留，且 `LICENSE`、`THIRD_PARTY_NOTICES.md`、`maa_dropin/README_zh.md` 非空并与文档同步（`package_release.py` 缺失任一许可/说明文件会直接报错阻断）。
- [ ] 运行零 PyTorch CPU 单元测试全绿：
  ```bash
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" python -m pytest tests -q --tb=short
  ```
- [ ] 运行打包脚本干跑演练：
  ```bash
  python scripts/package_release.py --version v4.0.0 --dry-run
  ```

### 步骤 2：打标签触发 GitHub Actions CI 构建 Draft Release（初始 4 项哈希）

```bash
git tag -a v4.0.0 -m "Release v4.0.0: Joint v4 + 0.55M Rollout Tiny-Net + ABI v3 Native Engine"
git push origin v4.0.0
```

- [ ] 等待 `.github/workflows/ci.yml` 与 `.github/workflows/release.yml` 全部绿灯完成。
- [ ] 核对 Actions 日志确认 `build_native.py --target all --verify-no-vex --strict-verify` 通过，且 Draft Release `v4.0.0` 已上传 `stella-maa-dropin-v4.0.0-win-x64.zip`、`stella-maa-dropin-v4.0.0-pure-py.zip`、`stella_sim_native.dll`、`stella_fast.dll`、`release_manifest.json` 与初始 **4 行** `SHA256SUMS.txt`（`sha256sums_entries = 4`）。

### 步骤 3：使用 `package_release.py --finalize-dir` 核验 4 份官方 `.npz` 并统一封账为 8 项

从 Draft Release 拉取 CI 构建产物，调用 `scripts/package_release.py --finalize-dir` 对本地 `artifacts/exports/` 下的 4 份冻结 `.npz` 权重执行字节数与 SHA256 严格核验，**一键同步重写 8 行 `SHA256SUMS.txt` 与封账后的 `release_manifest.json`**（自动将 `"finalized": true`、`"skip_weights": false`、`"sha256sums_entries": 8` 写入同一事实源）：

```bash
# 1) 下载 CI Draft Release 中的全部初始构建资产至临时封账目录
gh release download v4.0.0 -D dist/release_finalize

# 2) 调用 --finalize-dir 严格核验 4 份官方 .npz 并原地封账更新 8 项 SHA256SUMS.txt 与 release_manifest.json
python scripts/package_release.py \
  --version v4.0.0 \
  --finalize-dir dist/release_finalize \
  --exports-dir artifacts/exports

# 3) 上传 4 份权重并同步覆盖 8 项封账版 SHA256SUMS.txt 与 release_manifest.json
gh release upload v4.0.0 \
  artifacts/exports/stella_universal_joint_v4.npz \
  artifacts/exports/stella_light_dust_rsi_v4.npz \
  artifacts/exports/stella_rollout_tiny_univ_v4.npz \
  artifacts/exports/stella_rollout_tiny_ld_v4.npz \
  dist/release_finalize/SHA256SUMS.txt \
  dist/release_finalize/release_manifest.json \
  --clobber
```

### 步骤 4：发布前全资产回拉抽检与正式公开

- [ ] 新建空目录执行 `gh release download v4.0.0 -D dist/download_check`，确认目录下共 `10` 个文件（`8` 项资产 + `SHA256SUMS.txt` + `release_manifest.json`），运行 `sha256sum -c SHA256SUMS.txt` 确认 **8 项全部返回 `OK`**，且 `release_manifest.json` 中 `"sha256sums_entries": 8`、`"skip_weights": false`。
- [ ] 确认 Release 正文包含：`greedy` vs `search (500ms)` 模式区分表、`light_dust_*` 单队专精警示、安装前 7 个宿主文件 SHA256 校验与时间戳备份提示，以及国服 2.0.0 已测 / 日服（JP）未验证声明。
- [ ] 取消草稿状态正式发布：
  ```bash
  gh release edit v4.0.0 --draft=false
  ```

---

## 3. 用户端文件校验命令

下载 Release 资产后，建议在部署前核对 SHA256：

```powershell
# Windows PowerShell（核对单个文件）
Get-FileHash .\stella_universal_joint_v4.npz -Algorithm SHA256
```

```bash
# Linux / macOS / Git Bash（一键校验本地已下载的资产条目）
sha256sum -c --ignore-missing SHA256SUMS.txt
```
