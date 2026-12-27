# Release `v4.0.0` 文件与校验清单

这里列出 **Stella Tower Lab `v4.0.0`** 的全部 GitHub Release 发行文件、字节数、64 位 SHA256、纯贪心与在线搜索的成绩对照，以及构建发布步骤。

> [!WARNING]
> **版本兼容性**：本 Release 已正式公开，共有 **10 个文件**（8 项资产 + `SHA256SUMS.txt` + `release_manifest.json`）。其中的两个 `stella-maa-dropin-*.zip` 压缩包只适配**旧版 `MaaStellaSora v1.10.2`（`git:e649527`）**，**别安装到 `v1.13.0+` 上**。

大体积 `.npz` 权重和编译好的 `.dll` / `.so` 不放进 Git 源码仓。发版分两步完成：
1. **CI 先出草稿（`--skip-weights`）**：`.github/workflows/release.yml` 在干净的 `windows-latest` Runner 上编译双 DLL、打包双 ZIP，先写入前 **4 项**校验行（2 ZIP + 2 DLL，`sha256sums_entries = 4`）。
2. **补齐权重并更新校验清单**：校验上传 4 份冻结 `.npz` 权重，把 `SHA256SUMS.txt` 和 `release_manifest.json` 更新为完整的 **8 项**（`skip_weights = false`，`sha256sums_entries = 8`）后取消草稿正式发布。

---

## 1. Release `v4.0.0` 文件清单（8 项校验资产 + 2 份元数据）

### 1.1 模型权重（4 份 `.npz`，只依赖 NumPy）

| 文件名 | 大小 | SHA256 | 对应档位与说明 |
| --- | ---: | --- | --- |
| `stella_universal_joint_v4.npz` | 36,445,706 B (34.76 MB) | `016c68f863ed65245a6833917d7d259c4f298363bc5ef6a36d139583888eec48` | **通用默认主网（`universal`）**：`172/88` 双阶段门控头，适合多队日常（成绩对照见 §1.1.1） |
| `stella_rollout_tiny_univ_v4.npz` | 2,246,194 B (2.14 MB) | `8c1071637890c19c3d1bc8bd6699b0cb1ccbfe6f7cc35c9b673a68af01868d7a` | **通用 `0.55M` 滚演小网**（557,349 参数，验证集 Top-1 一致率 `92.01%`，配合 `universal` 的 `native_tiny` 搜索） |
| `stella_light_dust_rsi_v4.npz` | 36,427,222 B (34.74 MB) | `7743a133cee9b95a34beb722a29a0315a49c167f64ea862355e2b7272b4ec28f` | **光尘沙单队专精主网（`light_dust_special` / `light_dust_afk`）**：只适合光尘沙一图流（`cap=68`）；**其他队伍别用**（夜猫咪 50 潜纯贪心会跌到 `4.69%`） |
| `stella_rollout_tiny_ld_v4.npz` | 2,246,182 B (2.14 MB) | `d8c06e9ba9ac06bdac09315de33b876cc714fafba2c75726365d75c38bb449fc` | **光尘沙 `0.55M` 滚演小网**（557,349 参数，验证集 Top-1 一致率 `93.91%`，配合 `light_dust_*` 搜索） |

#### 1.1.1 各权重在纯贪心与在线搜索下的成绩

评测基于留出集同种子配对（`BLIND_SEED=2026880000`，`0/0` 用 `2027380000`，每套件 `N=192` 对，27 臂共 `5,184` 次整塔运行）。`search (500ms)` 指配合对应 `0.55M` 小网和 C++17 `stella_sim_native.dll` 的 `v4_tiny_500ms`（`500 ms` 为软时间预算，`f20_exact` 状态上限 `max_states=20,000`）。没跑过搜索的组合标为 `—`。

| 主网权重（档位） | 套件（道具模式，`N=192`） | 纯贪心 `greedy`（无 DLL / `pure-py`） | 在线搜索 `search (500ms)`（+ 小网 & DLL） | 在线搜索 `search (2-ply 2000ms)`（+ 小网 & DLL） |
| --- | --- | ---: | ---: | ---: |
| `stella_universal_joint_v4.npz` (`universal`) | `meta32_all_elements` (`5/15`，32 队) | `48/192 = 25.00%` | **`67/192 = 34.90%`** | `63/192 = 32.81%` |
| `stella_universal_joint_v4.npz` (`universal`) | `meta32_all_elements` (`0/0` 零道具) | **`9/192 = 4.69%`** | `—`（未跑搜索） | `—`（未跑搜索） |
| `stella_universal_joint_v4.npz` (`universal`) | `light_dust_yemao_50` (`5/15` Zero-Shot) | **`26/192 = 13.54%`** | `—`（未跑搜索） | `—`（未跑搜索） |
| `stella_universal_joint_v4.npz` (`universal`) | `light_dust_guide` (`0/0` 零道具) | `3/192 = 1.56%` | `—`（未跑搜索） | `—`（未跑搜索） |
| `stella_light_dust_rsi_v4.npz` (`light_dust_*`) | `light_dust_guide` (`5/15` 单队专精) | `105/192 = 54.69%` | **`126/192 = 65.62%`** | **`129/192 = 67.19%`** |
| `stella_light_dust_rsi_v4.npz` (`light_dust_*`) | `light_dust_yemao_50` (`5/15` 跨队反例) | `9/192 = 4.69%` | `—`（未跑搜索） | `—`（未跑搜索） |

### 1.2 CI 构建包与独立动态库（4 项资产 + 2 份元数据）

下面这些文件由 `.github/workflows/release.yml` 在 `windows-latest` 上跑 `scripts/build_native.py --target all --verify-no-vex --strict-verify` 和 `scripts/package_release.py` 生成；打包时会解压两个 `.zip` 实跑宿主激活、`native_tiny`、`f20_exact` 和无 DLL 回退冒烟测试：

| 文件名 | 分类 | 说明 | `SHA256SUMS.txt` 行次 |
| --- | --- | --- | --- |
| `stella-maa-dropin-v4.0.0-win-x64.zip` | 适配包 (`#1/8`) | Windows x64 `MaaStellaSora v1.10.2` 零 PyTorch 适配包（共 `23` 项：`joint_engine/*` + CI 编译的 `stella_sim_native.dll` + 基于 `git:e649527` 的 7 个宿主覆盖文件 + `README_zh.md`/`LICENSE`/`THIRD_PARTY_NOTICES.md`，不含 `.npz`） | 第 1～4 项（CI 草稿生成） |
| `stella-maa-dropin-v4.0.0-pure-py.zip` | 适配包 (`#2/8`) | 纯 Python/NumPy 适配包（共 `22` 项：不含 `.dll` 和 `.npz`，其余同上） | 第 1～4 项（CI 草稿生成） |
| `stella_sim_native.dll` | 独立 DLL (`#3/8`) | Windows x64 C++17 ABI v3 整塔模拟与 `8.9M`/`0.55M` 融合前向动态库（标量回退路径经 `dumpbin` 检查不含 VEX/EVEX 指令；评测参考构建 `398,336 B`，SHA256 `5f84f211f8a36e077fa93d0a40db1e77ec809aa054e8833cc00ad7be15295bfe`） | 第 1～4 项（CI 草稿生成） |
| `stella_fast.dll` | 独立 DLL (`#4/8`) | Windows x64 C++17 特征编码与终局精确修补加速库（标量回退路径同样不含 VEX/EVEX 指令，供离线模拟和批量评测用） | 第 1～4 项（CI 草稿生成） |
| `SHA256SUMS.txt` | 校验表 | SHA256 校验列表：CI 草稿阶段含前 **4 行**（2 ZIP + 2 DLL），补齐权重后含完整 **8 行**（2 ZIP + 2 DLL + 4 NPZ） | 元数据文件 |
| `release_manifest.json` | 元数据 | 记录归档文件列表、冒烟测试摘要、双 DLL 哈希、4 份 `.npz` 校验结果及 `sha256sums_entries`（草稿 `4`，正式版 `8`） | 元数据文件 |

### 1.3 可选历史参考权重（复现旧版纯贪心对照用，不在 `v4.0.0` 资产内）

如果环境不能加载 C++ 动态库、只跑纯 NumPy 贪心，且更看重 `meta32_all_elements (5/15)` 贪心毕业率（`v2_univ_pure` `55/192 = 28.65%` vs `v4_univ_pure` `48/192 = 25.00%`），评测里的历史对照权重如下：

| 文件名 | 大小 | SHA256 | 用途 |
| --- | ---: | --- | --- |
| `stella_universal_joint_v2.npz` | 35,693,370 B (34.04 MB) | `b98b671d6aacd74cfd57e9f98188b8b95a05f0e8a04782039506f6677c010867` | `v2_univ_pure` / `v3_univ_500ms` 历史对照 |
| `stella_light_dust_rsi_v2.npz` | 35,692,218 B (34.04 MB) | `cdeb7f5c015c316626eee1d5fa53287a47d5fac4f077d015ce6b9b02cc59b2e4` | `v2_ld_pure` / `v3_ld_500ms` 历史对照 |

> 原版纯潜能基线参考：`Cadenza-II.pt`（SHA256 `083f54d5408fe4d13d67e3d7c225ffa8db6a2555b88486e2d7f73c4855f64de4`），`MaaStellaSora` 导出的 `v2.npz`（`18,204,152 B`，SHA256 `fddfdad9b82757e1c4f7bff367d2597517e0b4bfbe5b72332465719c9904d4dd`）。

---

## 2. 发布步骤（供复现或后续发版参考）

### 步骤 1：发版前检查

- [ ] 确认工作区干净，源码树里没有 `.dll` / `.so` / `.npz` / `.pt` / `.sqlite3` 二进制文件。
- [ ] 确认仓库没有本地私有路径残留，且 `LICENSE`、`THIRD_PARTY_NOTICES.md`、`maa_dropin/README_zh.md` 都在且非空（缺了任一份 `package_release.py` 会直接报错）。
- [ ] 跑通纯 CPU 单元测试：
  ```bash
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCH_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" python -m pytest tests -q --tb=short
  ```
- [ ] 干跑一次打包脚本：
  ```bash
  python scripts/package_release.py --version v4.0.0 --dry-run
  ```

### 步骤 2：打 tag 触发 GitHub Actions 草稿构建（前 4 项校验）

```bash
git tag -a v4.0.0 -m "Release v4.0.0: Joint v4 + 0.55M Rollout Tiny-Net + ABI v3 Native Engine"
git push origin v4.0.0
```

- [ ] 等 `.github/workflows/ci.yml` 和 `.github/workflows/release.yml` 全部变绿。
- [ ] 检查 Actions 日志确认 `build_native.py --target all --verify-no-vex --strict-verify` 通过，草稿里已上传 `stella-maa-dropin-v4.0.0-win-x64.zip`、`stella-maa-dropin-v4.0.0-pure-py.zip`、`stella_sim_native.dll`、`stella_fast.dll`、`release_manifest.json` 和前 **4 行** `SHA256SUMS.txt`（`sha256sums_entries = 4`）。

### 步骤 3：补齐 4 份 `.npz` 并更新为 8 项校验清单

下载 CI 草稿产物，运行 `scripts/package_release.py --finalize-dir` 核对本地 `artifacts/exports/` 下的 4 份 `.npz` 字节数和 SHA256，同步重写 8 行 `SHA256SUMS.txt` 与 `release_manifest.json`（自动写入 `"finalized": true`、`"skip_weights": false`、`"sha256sums_entries": 8`）：

```bash
# 1) 拉取 CI 草稿里的全部文件
gh release download v4.0.0 -D dist/release_finalize

# 2) 校验 4 份 .npz 并原地更新 SHA256SUMS.txt 和 release_manifest.json
python scripts/package_release.py \
  --version v4.0.0 \
  --finalize-dir dist/release_finalize \
  --exports-dir artifacts/exports

# 3) 上传 4 份权重并覆盖更新后的校验文件
gh release upload v4.0.0 \
  artifacts/exports/stella_universal_joint_v4.npz \
  artifacts/exports/stella_light_dust_rsi_v4.npz \
  artifacts/exports/stella_rollout_tiny_univ_v4.npz \
  artifacts/exports/stella_rollout_tiny_ld_v4.npz \
  dist/release_finalize/SHA256SUMS.txt \
  dist/release_finalize/release_manifest.json \
  --clobber
```

### 步骤 4：回拉抽检后正式发布

- [ ] 新建空目录执行 `gh release download v4.0.0 -D dist/download_check`，确认一共 `10` 个文件（8 项资产 + `SHA256SUMS.txt` + `release_manifest.json`），`sha256sum -c SHA256SUMS.txt` 8 项全部 `OK`，且 `release_manifest.json` 里 `"sha256sums_entries": 8`、`"skip_weights": false`。
- [ ] 核对 Release 正文已写清 `greedy` 与 `search` 的成绩区别、`light_dust_*` 单队提醒、`v1.10.2` 兼容范围、安装备份提示，以及国服 2.0.0 已测 / 日服（JP）未测。
- [ ] 取消草稿状态：
  ```bash
  gh release edit v4.0.0 --draft=false
  ```

---

## 3. 下载后的本地校验

```powershell
# Windows PowerShell（校验单个文件）
Get-FileHash .\stella_universal_joint_v4.npz -Algorithm SHA256
```

```bash
# Linux / macOS / Git Bash（校验已下载的文件）
sha256sum -c --ignore-missing SHA256SUMS.txt
```
