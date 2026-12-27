# MaaStellaSora 零 PyTorch 热插拔部署指南（v4.0.0）

本指南面向希望在 `<MaaStellaSora>` 中体验 **Stella Tower Lab v4 联合抓牌与在线规划引擎** 的用户与维护者。整套热插拔包完全**零 PyTorch 依赖**，仅依赖 `<MaaStellaSora>` 自带的嵌入式 Python 3.10+ 与 `numpy`，无需安装额外 Python 包，并支持按哈希校验的安全备份、一键切回原版 `cadenza_v2` 或逐字节物理回滚。

> [!WARNING]
> **仅限历史基线 `MaaStellaSora v1.10.2`（`git:e649527`）**：上游 `MaaStellaSora v1.13.0+` 已原生内置潜能＋协奏联合模型并重构了 `value_model.py` 等全部模块，**请勿在 `v1.13.0+` 上安装本热插拔覆盖包**（安装器 SHA256 门禁会自动拒绝）。面向 `v1.13.0+` 的贡献现已转为独立纯标准库结算修补顾问，详见 [UPSTREAM_FEEDBACK_DRAFTS.md](UPSTREAM_FEEDBACK_DRAFTS.md)。

> [!IMPORTANT]
> **安装前请确认以下四项边界前提**
> 1. **区服验证范围**：本适配包仅在**国服 2.0.0 Windows x64 客户端**完成实机测试；**日服（JP）尚未经过实机验证**，请勿在未核对事件映射与识别规则前用于日服。
> 2. **上游 `MaaStellaSora` 基线兼容性**：热插拔包内含 7 个基于上游 `MaaStellaSora` MIT 基线 **`git:e649527db59079ba7966c425bc27e7ea23a23cce`**（简称 `git:e649527`）适配的宿主覆盖文件（用于激活 `joint_engine/`、商店 `BUY_NOTE` 音符购买、可观测性遥测与结算修补清单）。下方第 1 节安装器与 PowerShell 脚本会在覆盖前按 LF 归一化（同时兼容 LF git blob 与 Windows CRLF 签出）校验这 7 个文件的原版 SHA256，并在安装后写入 `joint_engine/.installed_overlay.json`：无论首次安装还是后续切包/回滚，只要检测到宿主文件存在外部升级或自定义修改，都会立即报错阻断以防止跨版本混装。
> 3. **纯 NumPy 贪心 vs C++17 在线搜索**：Windows x64 用户推荐下载 `win-x64` 包（内置经 CI 编译且零 VEX 校验的 `stella_sim_native.dll`），配合 `0.55M` 滚演小网可启用 `v4_univ_tiny_500ms`（在冻结留出集、同种子配对评测 `meta32 5/15` `N=192` 对上达 **`67/192 = 34.90%`**，较原版 `50/192 = 26.04%` 提升 `+8.85pp`，双尾 McNemar `p=0.0186`）。若使用无 DLL 的 `pure-py` 包或关闭在线搜索，引擎自动 fail-open 回退至约 `3.6～3.8 ms` 纯 NumPy 贪心；需如实说明：纯贪心模式下 `meta32 (5/15)` 表现 `v2_univ_pure`（`55/192 = 28.65%`）高于 `v4_univ_pure`（`48/192 = 25.00%`），v4 通用主网的完整优势需配合 `0.55M` 小网与原生 DLL 发挥。
> 4. **单队专精权重警示**：`light_dust_special` 与 `light_dust_afk` 仅面向「光尘沙一图流（`cap=68`）」单队训练，跨队泛化会显著回撤（Zero-Shot 夜猫咪 50 潜纯贪心跌至 `9/192 = 4.69%`），**严禁作为多队日常默认档使用**。

---

## 1. 第一步：下载资产、核验宿主 SHA256、独立时间戳备份并部署

### 1.1 从 GitHub Releases `v4.0.0` 下载资产

完整 8 项校验资产清单见 [RELEASE_MANIFEST_v4.0.0.md](RELEASE_MANIFEST_v4.0.0.md)：

1. **热插拔代码包（二选一）**：
   - `stella-maa-dropin-v4.0.0-win-x64.zip`（共 `23` 项，推荐：含自包含 `joint_engine/*`、CI 编译 `stella_sim_native.dll`、7 个基于 `git:e649527` 的宿主覆盖文件，以及 `README_zh.md`、`LICENSE`、`THIRD_PARTY_NOTICES.md`）
   - `stella-maa-dropin-v4.0.0-pure-py.zip`（共 `22` 项：不含 `stella_sim_native.dll`，其余同上）
2. **模型权重 `.npz`（按需下载并核对 SHA256）**：

| 权重文件 | 精确体积 | 预期 64 位 SHA256 | 下载建议 |
| --- | ---: | --- | --- |
| `stella_universal_joint_v4.npz` | 36,445,706 B (34.76 MB) | `016c68f863ed65245a6833917d7d259c4f298363bc5ef6a36d139583888eec48` | **通用必下（`universal` 主网）** |
| `stella_rollout_tiny_univ_v4.npz` | 2,246,194 B (2.14 MB) | `8c1071637890c19c3d1bc8bd6699b0cb1ccbfe6f7cc35c9b673a68af01868d7a` | **通用必下（`universal` `0.55M` 小网）** |
| `stella_light_dust_rsi_v4.npz` | 36,427,222 B (34.74 MB) | `7743a133cee9b95a34beb722a29a0315a49c167f64ea862355e2b7272b4ec28f` | 可选：仅刷光尘沙一图流时下载 |
| `stella_rollout_tiny_ld_v4.npz` | 2,246,182 B (2.14 MB) | `d8c06e9ba9ac06bdac09315de33b876cc714fafba2c75726365d75c38bb449fc` | 可选：仅刷光尘沙一图流时下载 |

```powershell
# 下载后核对权重 SHA256
Get-FileHash .\stella_universal_joint_v4.npz -Algorithm SHA256
```

### 1.2 安全预检、时间戳备份与解压安装（`scripts/install_dropin.py` 或等效 PowerShell）

请**不要**使用固定备份目录配合 `Copy-Item -Force` 反复覆盖（否则二次重装会把适配后的文件覆盖进原版备份，导致无法真正回滚），也**不要**在不清理旧 `joint_engine/` 的情况下直接跨包覆盖解压（否则从 `win-x64` 切到 `pure-py` 会残留旧 `.dll`）。

**方式 A（已克隆本源码仓，或使用 `<MaaStellaSora>\python\python.exe` 运行 `scripts/install_dropin.py`，推荐）**：

```powershell
$MAA = "<MaaStellaSora>"
# 1) 安装前预检 7 个宿主文件是否为原版 git:e649527
& (Join-Path $MAA "python\python.exe") scripts\install_dropin.py check --maa-root $MAA

# 2) 安全备份至 <MaaStellaSora>\agent\custom\climb_tower_neural\backup_stock_<timestamp>、清空旧 joint_engine/ 并解压核验
& (Join-Path $MAA "python\python.exe") scripts\install_dropin.py install --maa-root $MAA --zip .\stella-maa-dropin-v4.0.0-win-x64.zip
```

**方式 B（仅下载了 Release `.zip` 包、无本源码仓时的等效独立 PowerShell 5.1+ 脚本）**：

上游 `MaaStellaSora` 基线 commit `e649527db59079ba7966c425bc27e7ea23a23cce` 下 7 个原版宿主文件的权威 SHA256 对照表（`install_dropin.py` 与下方 PowerShell 脚本均对 `CRLF -> LF` 归一化后校验，因此无论你的客户端是 LF 还是 Windows CRLF 签出均可精确识别）：

| 宿主文件名 | 原版 SHA256（LF / Git Blob，`eol=lf`） | 原版 SHA256（Windows CRLF，`autocrlf=true`） |
| --- | --- | --- |
| `value_model.py` | `f9bef356c81e7bbfeeef00b524e042fecf47c8de786ec8993f83f6a4dc60db92` | `209342b1b1c17b6983cd39d1f0ad8d29c4b040d1515a2c0448705842224140b1` |
| `shop.py` | `559bf8b94f1452371617f1df8dbb598c5407542b93e164109bdba97723e3f190` | `ffea8550d2ebe7e77ef5d6ba6728e60b3f29c5c88af730d8784409f6a713e90b` |
| `maa_hook.py` | `c0eb41b476221853b0c64f26fda8f0915d9602dd371def8d2a57d89fb46c8a51` | `039d92ae67d15cb5bd26444572b220da90e04163e9991247ad5a75ae5e2a25df` |
| `settlement_reader.py` | `3f2f9cb2401fece295430d76ec440707c0bb9fa93e471efb6d1a76e69596c666` | `39977152b0b15bfdeb478e88d48a759d50bc4c9447434dd0a3c6925653d41b0d` |
| `potential_adapter.py` | `f0726284d04246b7a477b4314bbd84fe64f2e647e5f5a47ae9670d447026f7ae` | `d70a2542b5b8b317fca5da6438bec38fcd400ff03b190c09eec827894f5bce58` |
| `observation.py` | `2c345432c9c33d2469038605ee5c8a1b66542688a6a660f98b1fdae44d0b6ff5` | `eef59432b011978e6861a3af5e4ce114d0f0fb54bdc986983a85af23d6d10e2f` |
| `decision_log.py` | `4d01915ec1c330935d0adfc2138d6041ae0c804b2dffba077ae009b35d711f8b` | `a0012cfaa550af9c071b45ad863e697d4c8fe5e04c50defbe1a100f157d49652` |

以下脚本与 `scripts/install_dropin.py` 采用完全一致的备份目录约定（`<MaaStellaSora>\agent\custom\climb_tower_neural\backup_stock_<timestamp>`）与安装清单（`joint_engine\.installed_overlay.json`），两者可自由互操作：
1. 按 LF 归一化核对全部 7 个宿主文件的 SHA256：
   - **全部匹配原版 `stock`** → 若尚无已验哈希的 `backup_stock_*`，创建永不覆写的独立时间戳备份目录 `backup_stock_<timestamp>`；
   - **处于已安装状态（存在 `joint_engine\` 与已验哈希的 `backup_stock_*`）且全部 7 个当前宿主文件均匹配 `joint_engine\.installed_overlay.json` 或当前待装 ZIP 的 overlay 哈希** → 识别为幂等重装或 `win-x64 ↔ pure-py` 切包，**跳过备份**防污染；
   - **任何宿主文件不匹配（例如已装 overlay 后 `MaaStellaSora` 更新器或用户改动了 `shop.py` 等文件，或缺少有效原版备份）** → **立即报错阻断**，绝不静默覆盖外部改动；
2. 解压前先清空已有 `joint_engine\` 目录，杜绝残留旧 `stella_sim_native.dll`；
3. 解压部署并写入 `joint_engine\.installed_overlay.json`。

```powershell
$ErrorActionPreference = "Stop"
$MAA = "<MaaStellaSora>"
$ZIP_PATH = "<DropinZipPath>"   # e.g. .\stella-maa-dropin-v4.0.0-win-x64.zip
$DST = Join-Path $MAA "agent\custom\climb_tower_neural"
$BASELINE_COMMIT = "e649527db59079ba7966c425bc27e7ea23a23cce"

# MaaStellaSora git:e649527db59079ba7966c425bc27e7ea23a23cce LF-normalized stock SHA256s (matches both LF & CRLF stock)
$STOCK_LF_HASHES = [ordered]@{
    "value_model.py"       = "f9bef356c81e7bbfeeef00b524e042fecf47c8de786ec8993f83f6a4dc60db92"
    "shop.py"              = "559bf8b94f1452371617f1df8dbb598c5407542b93e164109bdba97723e3f190"
    "maa_hook.py"          = "c0eb41b476221853b0c64f26fda8f0915d9602dd371def8d2a57d89fb46c8a51"
    "settlement_reader.py" = "3f2f9cb2401fece295430d76ec440707c0bb9fa93e471efb6d1a76e69596c666"
    "potential_adapter.py" = "f0726284d04246b7a477b4314bbd84fe64f2e647e5f5a47ae9670d447026f7ae"
    "observation.py"       = "2c345432c9c33d2469038605ee5c8a1b66542688a6a660f98b1fdae44d0b6ff5"
    "decision_log.py"      = "4d01915ec1c330935d0adfc2138d6041ae0c804b2dffba077ae009b35d711f8b"
}

function Get-LfSha256FromBytes([byte[]]$Bytes) {
    $ms = New-Object System.IO.MemoryStream
    for ($i = 0; $i -lt $Bytes.Length; $i++) {
        if ($Bytes[$i] -eq 13 -and ($i + 1) -lt $Bytes.Length -and $Bytes[$i + 1] -eq 10) { continue }
        $ms.WriteByte($Bytes[$i])
    }
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        return ([BitConverter]::ToString($sha.ComputeHash($ms.ToArray()))).Replace("-", "").ToLowerInvariant()
    } finally {
        $sha.Dispose()
        $ms.Dispose()
    }
}

function Get-LfSha256FromFile([string]$Path) {
    return Get-LfSha256FromBytes ([System.IO.File]::ReadAllBytes($Path))
}

if (-not (Test-Path $DST)) { throw "Target directory not found: $DST" }
if (-not (Test-Path $ZIP_PATH)) { throw "Drop-in archive not found: $ZIP_PATH" }

Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::OpenRead((Resolve-Path $ZIP_PATH).Path)
$ZIP_LF_HASHES = [ordered]@{}
try {
    foreach ($f in $STOCK_LF_HASHES.Keys) {
        $entry = $zip.GetEntry($f)
        if ($null -eq $entry) { throw "Archive missing required host file: $f" }
        $stream = $entry.Open()
        $msEntry = New-Object System.IO.MemoryStream
        try {
            $stream.CopyTo($msEntry)
            $ZIP_LF_HASHES[$f] = Get-LfSha256FromBytes ($msEntry.ToArray())
        } finally {
            $msEntry.Dispose()
            $stream.Dispose()
        }
    }
} finally {
    $zip.Dispose()
}

# Locate existing verified stock backups matching git:e649527db590
$verifiedBackups = @()
foreach ($bdir in @(Get-ChildItem -Path $DST -Directory -Filter "backup_stock_*" -ErrorAction SilentlyContinue | Sort-Object Name)) {
    $ok = $true
    foreach ($f in $STOCK_LF_HASHES.Keys) {
        $bf = Join-Path $bdir.FullName $f
        if ((-not (Test-Path $bf)) -or ((Get-LfSha256FromFile $bf) -ne $STOCK_LF_HASHES[$f])) {
            $ok = $false; break
        }
    }
    if ($ok) { $verifiedBackups += $bdir.FullName }
}

# Read existing joint_engine/.installed_overlay.json if present
$JE = Join-Path $DST "joint_engine"
$MANIFEST_FILE = Join-Path $JE ".installed_overlay.json"
$MANIFEST_LF_HASHES = @{}
if (Test-Path $MANIFEST_FILE) {
    $mObj = Get-Content -Raw -Encoding UTF8 $MANIFEST_FILE | ConvertFrom-Json
    if ($null -ne $mObj.overlay_lf_sha256) {
        foreach ($f in $STOCK_LF_HASHES.Keys) {
            $val = $mObj.overlay_lf_sha256.$f
            if ($val) { $MANIFEST_LF_HASHES[$f] = ([string]$val).ToLowerInvariant() }
        }
    }
}

$allStock = $true
$allKnownOverlay = $true
$mismatchDetails = @()
foreach ($f in $STOCK_LF_HASHES.Keys) {
    $liveFile = Join-Path $DST $f
    if (-not (Test-Path $liveFile)) {
        throw "Missing host file $liveFile; aborting install."
    }
    $h = Get-LfSha256FromFile $liveFile
    $isStock = ($h -eq $STOCK_LF_HASHES[$f])
    $isZipOverlay = ($h -eq $ZIP_LF_HASHES[$f])
    $isManifestOverlay = ($MANIFEST_LF_HASHES.ContainsKey($f) -and ($h -eq $MANIFEST_LF_HASHES[$f]))
    if (-not $isStock) { $allStock = $false }
    if (-not ($isZipOverlay -or $isManifestOverlay)) { $allKnownOverlay = $false }
    if ((-not $isStock) -and (-not $isZipOverlay) -and (-not $isManifestOverlay)) {
        $mismatchDetails += ("{0} (lf_sha256={1})" -f $f, $h)
    }
}

if ($allStock) {
    if ($verifiedBackups.Count -eq 0) {
        $ts = Get-Date -Format "yyyyMMdd_HHmmss"
        $BAK = Join-Path $DST "backup_stock_$ts"
        $suf = 1
        while (Test-Path $BAK) {
            $BAK = Join-Path $DST ("backup_stock_{0}_{1}" -f $ts, $suf)
            $suf++
        }
        New-Item -ItemType Directory -Path $BAK -ErrorAction Stop | Out-Null
        foreach ($f in $STOCK_LF_HASHES.Keys) {
            Copy-Item (Join-Path $DST $f) (Join-Path $BAK $f) -ErrorAction Stop
        }
        Write-Host "[OK] Verified 7 stock files (git:e649527db590); created backup: $BAK"
    } else {
        Write-Host "[OK] Verified stock backup already exists: $($verifiedBackups[0])"
    }
} elseif ((Test-Path $JE) -and $allKnownOverlay -and ($verifiedBackups.Count -gt 0)) {
    Write-Host "[OK] Verified existing v4 overlay + stock backup $($verifiedBackups[0]); skipping backup."
} else {
    throw ("Pre-flight BLOCKED (modified_after_install / unknown upstream host / missing stock backup):`n  " + ($mismatchDetails -join "`n  "))
}

# Clean existing joint_engine/ before extracting (prevents stale DLL when switching win-x64 -> pure-py)
if (Test-Path $JE) {
    Remove-Item $JE -Recurse -Force
}

Expand-Archive -Path $ZIP_PATH -DestinationPath $DST -Force

# Record installed overlay LF hashes in joint_engine/.installed_overlay.json
$manifestPayload = [ordered]@{
    baseline_commit   = $BASELINE_COMMIT
    overlay_lf_sha256 = $ZIP_LF_HASHES
} | ConvertTo-Json -Depth 4
[System.IO.File]::WriteAllText($MANIFEST_FILE, $manifestPayload + "`n", (New-Object System.Text.UTF8Encoding($false)))
Write-Host "[OK] Deployed drop-in and wrote .installed_overlay.json in: $DST"
```

然后将下载好的 `.npz` 权重放入 `<MaaStellaSora>\agent\custom\climb_tower_neural\models\`（原版 `models\v2.npz` 保持不动）：

```text
<MaaStellaSora>/agent/custom/climb_tower_neural/
├── value_model.py                     # ↓ 7 个来自热插拔 zip 的 MIT 适配宿主文件（基于 git:e649527）
├── shop.py
├── maa_hook.py
├── settlement_reader.py
├── potential_adapter.py
├── observation.py
├── decision_log.py
├── joint_engine/                      # 每次安装前先清空再展开，杜绝残留旧 DLL
│   ├── __init__.py
│   ├── advisor.py
│   ├── config.json
│   ├── event_parity.py
│   ├── f20_exact.py
│   ├── features.py
│   ├── modifiers.py
│   ├── native_sim.py
│   ├── objectives.py
│   ├── online_search.py
│   ├── policy.py
│   ├── tiny_rollout.py
│   └── stella_sim_native.dll          # 仅 win-x64 包附带；pure-py 包无此文件，自动回退纯 NumPy
└── models/
    ├── v2.npz                         # MaaStellaSora 原版纯潜能权重（原样保留）
    ├── stella_universal_joint_v4.npz
    ├── stella_rollout_tiny_univ_v4.npz
    ├── stella_light_dust_rsi_v4.npz   # 可选：仅光尘沙专刷需要
    └── stella_rollout_tiny_ld_v4.npz  # 可选：仅光尘沙专刷需要
```

---

## 2. 档位切换（`model_profile`）与 `greedy` / `search` 表现对照

打开 `<MaaStellaSora>/agent/custom/climb_tower_neural/joint_engine/config.json`，修改顶层 `"model_profile"` 即可**原子联动**对应主网、滚演小网与在线搜索预设（下表严格区分纯贪心 `greedy` 与在线搜索 `search` 实测成绩，未评测搜索的组合标为 `—`）：

| `model_profile` | 原子绑定主网 + 小网 | 搜索预设 | 实机嵌入式 Py3.12 延迟（F10 店 / F19 搜索 / F20 精确） | 纯贪心 `greedy`（无 DLL / `pure-py`） | 在线搜索 `search`（`win-x64` + 小网） |
| --- | --- | --- | --- | --- | --- |
| **`universal`**（默认推荐） | `stella_universal_joint_v4.npz` + `stella_rollout_tiny_univ_v4.npz` | `v4_tiny_500ms` | `4.64 ms` / `25.06 ms` / `15.76 ms` | `meta32 5/15`: `25.00%` (`48/192`)<br>`meta32 0/0`: **`4.69%`** (`9/192`)<br>`yemao_50 5/15`: **`13.54%`** (`26/192`) | `meta32 5/15` (`500ms`): **`34.90%`** (`67/192`)<br>`meta32 0/0`: `—`（未跑搜索）<br>`yemao_50 5/15`: `—`（未跑搜索） |
| **`light_dust_special`** | `stella_light_dust_rsi_v4.npz` + `stella_rollout_tiny_ld_v4.npz` | `v4_tiny_500ms` | `4.30 ms` / `23.95 ms` / `15.04 ms` | `light_dust 5/15`: `54.69%` (`105/192`)<br>`yemao_50 5/15`（反例）: `4.69%` | `light_dust 5/15` (`500ms`): **`65.62%`** (`126/192`) |
| **`light_dust_afk`** | `stella_light_dust_rsi_v4.npz` + `stella_rollout_tiny_ld_v4.npz` | `v4_tiny_2ply_afk_2000ms` | `3.96 ms` / `180.12 ms` / `14.66 ms` | `light_dust 5/15`: `54.69%` (`105/192`) | `light_dust 5/15` (`2-ply 2000ms`): **`67.19%`** (`129/192`) |
| **`cadenza_v2`** | 原版 `models/v2.npz` | 关闭（`off`） | `1.44 ms` / `1.27 ms` | `meta32 5/15`: `26.04%` (`50/192`)<br>`light_dust 5/15`: `35.94%` (`69/192`) | —（纯潜能基线，不启用联合逻辑） |

> [!WARNING]
> **切勿将 `light_dust_special` 或 `light_dust_afk` 用于其他队伍！**  
> 这两个档位共用光尘沙单队专精主网，用于其他配队时会出现严重灾难性遗忘（Zero-Shot 夜猫咪 50 潜跌至 `9/192 = 4.69%`）。日常多队爬塔请始终保持 `"universal"`；启动前也可通过环境变量 `$env:STELLA_JOINT_PROFILE = "light_dust_special"` 临时覆盖单次会话。

> **关于 `500 ms` 预算与 `f20_exact` 优化目标的说明**：
> - `500 ms`（及 `2000 ms`）为**软时间预算**（C++ `steady_clock` 自适应守门 + `f20_exact` 精确展开状态数上限 `max_states=20,000`）；
> - 1-ply 搜索采用 Stage 1 初筛 + Stage 2 拼接样本的**两阶段成对筛选启发式门控**；
> - `f20_exact` 末店精确分支的内部 Bellman 最优准则为**期望分层综合总分 `R`**（字典序四元组 `ValTuple = (q_reward, p_grad, p_must6, p_c1)`，同分依次按 `p_grad, p_must6, p_c1` 破平）。

---

## 3. 四档纪录修改道具模式与早退建议日志

在 `joint_engine/config.json` 中调整 `"pot_budget"`（臻藏之酿，合法值 `0..5`）与 `"note_budget"`（万籁之音，合法值 `0..15`），**同一套 `.npz` 权重会实时切换条件化决策策略，无需更换权重**（传入超出上限或布尔类型值会在初始化阶段直接校验拒绝）：

| 道具模式 | `pot_budget`（臻藏之酿） | `note_budget`（万籁之音） | 适用场景 |
| --- | :---: | :---: | --- |
| **纯裸凹 (`0/0`)** | `0` | `0` | 不消耗任何修改道具（推荐配合 `universal`） |
| **仅用臻藏之酿 (`5/0`)** | `5` | `0` | 仅在结算后调潜能，音符靠局内裸刷 |
| **仅用万籁之音 (`0/15`)** | `0` | `15` | 潜能裸凹，仅靠万籁之音补齐 6 协奏 |
| **双道具全开 (`5/15`，默认)** | `5` | `15` | 臻藏 + 万籁全开，最大化 T0 硬毕业率 |

- **终局中文修补清单**：保持 `"print_postrun_plan": true` 时，结算阶段自动调用字典序精确求解器（万籁严格按 `(lv1_count, weighted_extra, -moved)` 优先保 6 条 Lv1 协奏，臻藏始终包含原始不拆级与锁必满候选对比），在日志单行输出可照抄的加减清单并落盘 `logs/last_postrun_plan.txt`；若结算识别到的主秘纹不足 3 张或协奏组不足 6 组，自动标记 `unknown` 并拒绝输出伪修补结论。
- **第 11 层早退建议日志（仅日志，不自动强退）**：默认 `"early_reset": { "enabled": false }`。将其设为 `true`（可调 `"floor": 11`、`"threshold": 0.05～0.10`）时，仅在预测毕业概率低于阈值时输出 **`[早退建议]` 止损提示日志**，**不会自动中止或重开当前对局**。

---

## 4. `must6` 跨队描述性分桶参考与等级/供体机制说明

> [!NOTE]
> **统计解读声明（跨队描述性分桶 ≠ 同队改盘因果承诺）**  
> 下表中的 `must6 = 10 / 11 / 12 / 13` 数据来自冻结留出集 `meta32_all_elements`（32 支不同预设队伍 × 6 个配对种子 = `192` 局，`5/15` 模式），属于**不同预设队伍之间的描述性分层统计**（各桶队伍的角色构成、次选目标 `cap` 与秘纹均不同，且未考虑同队簇内相关性）。它**不代表将同一支队伍直接改低目标等级后的保证毕业率收益，本评测也未衡量修改目标等级后的实战战斗伤害变化**。

| `must6` 分桶（硬目标级数） | 队伍数 / 对局数 `N` | 原版 `cadenza_v2_pure`（`k/N`, `95% Wilson CI`） | **v4 `universal` 搜索档 `v4_univ_tiny_500ms`**（`k/N`, `95% Wilson CI`） | 同桶补充对照说明 |
| --- | --- | --- | --- | --- |
| **`must6 = 10`**（`60` 级） | 3 队 / `N=18` | `10/18 = 55.56%` (`[33.72%, 75.44%]`) | **`14/18 = 77.78%`** (`[54.79%, 91.00%]`) | 纯贪心 `v4_univ_pure`: `7/18 = 38.89%` (`v2_univ_pure` 为 `14/18`)；单队光尘沙 `N=192` 专精 500ms 为 `126/192 = 65.62%` (`[58.66%, 71.98%]`) |
| **`must6 = 11`**（`66` 级） | 7 队 / `N=42` | `20/42 = 47.62%` (`[33.36%, 62.28%]`) | **`28/42 = 66.67%`** (`[51.55%, 78.99%]`) | 纯贪心 `v4_univ_pure`: `21/42 = 50.00%` (`[35.53%, 64.47%]`)；同在纯贪心 `v4_univ_pure` 下，单主控塞 8 张必满的 `yemao_50` (`N=192`) 为 `26/192 = 13.54%` (`[9.41%, 19.10%]`) |
| **`must6 = 12`**（`72` 级） | 10 队 / `N=60` | `19/60 = 31.67%` (`[21.31%, 44.23%]`) | **`20/60 = 33.33%`** (`[22.73%, 45.94%]`) | 纯贪心 `v4_univ_pure`: `18/60 = 30.00%` (`[19.90%, 42.51%]`) |
| **`must6 = 13`**（`78` 级） | 12 队 / `N=72` | `1/72 = 1.39%` (`[0.25%, 7.46%]`) | **`5/72 = 6.94%`** (`[3.00%, 15.25%]`) | 2-Ply 档 `6/72 = 8.33%` (`[3.88%, 17.01%]`)；`72` 局中 `34` 局未全解锁、`33` 局已全解锁未满、`5` 局毕业 |
| **合并桶 `10～12`** | 20 队 / `N=120` | `49/120 = 40.83%` (`[32.46%, 49.78%]`) | **`62/120 = 51.67%`** (`[42.81%, 60.42%]`) | 配对 `27W/14L`，双尾 McNemar `p=0.0596` |
| **全集 `10～13` 汇总** | 32 队 / `N=192` | `50/192 = 26.04%` (`[20.35%, 32.68%]`) | **`67/192 = 34.90%`** (`[28.51%, 41.87%]`) | 配对 `32W/15L`，双尾 McNemar `p=0.0186` |

### 为什么高 `must6` 与单主控堆叠预设的硬毕业率显著更低？

1. **`pot_eff`（目标截断有效级数）与真实总等级 `L` / 必满缺口 `D` / 可拆供给 `S` 的区分**：
   - 评测表中的 `pot_eff`（`mod_potential_effective = sum(min(target, modified_level))`）是**被预设目标 `target` 截断后的有效等级**（例如预设 `target=0` 的非目标卡即使升到 `Lv6`，对 `pot_eff` 的贡献仍为 `0`，但它能为 `臻藏之酿` 提供最多 `5` 级可拆供给），**绝不等于单局实际获取的普通潜能总级数 `L = sum(actual)`**（例如光尘沙一图流 `pot_eff` 均值 `63.33`，真实总等级 `L` 均值实为 `68.30`；`meta32` `v4_univ_tiny_500ms` 四桶真实总等级 `L` 均值为 `70.83 / 72.19 / 73.63 / 74.42`，范围 `60～82` 级）。
   - 20 层全塔战斗金币在实机 `10/10` 局与仿真中常见观测封顶值为 `4,430` 币（基础战斗币 `4,180` + 最多 `5×50` 额外战斗币；底层单次额外 50 币触发概率上限为 `100/101`，属高概率常见封顶值而非 100% 恒等常数）。
   - `臻藏之酿`（`pot_budget=5`）是**跨角色零和等级置换**：既不能将未获取的 `Lv0` 潜能解锁为 `Lv1`，也不能凭空增加 `L`，且每张被拆供体最低必须保留 `Lv1`；当全部必满卡已解锁时，只有在同时满足**必满缺口 `D = sum_must6(6 - actual) <= 5`** 且**非必满可拆供给 `S = sum_non_must6(max(actual - 1, 0)) >= D`** 时才能修补至全满 6。在 `meta32 (5/15)` 的 `must6=13`（`N=72`）桶中，`v4_univ_tiny_500ms` 共有 **`34` 局未全解锁**、**`33` 局已全解锁但未满**（占全解锁 `38` 局的 `86.84%`）、**`5` 局毕业**；对这 `33` 局已解锁未满对局的精确拆解显示，**`25` 局属于 `D > 5`（必满缺口 `6～12` 级，超出 5 点预算上限）**，另有 **`8` 局属于 `D <= 5 但 S < D`（缺口已在 `2～5` 级预算内、甚至其中 7 局总等级 `L` 已达 `78～80` 级，但因非必满卡保留 `Lv1` 底线后可拆供给 `S` 场均仅 `2.82` 级而不足以覆盖缺口）**（详见 [BENCHMARKS.md](BENCHMARKS.md) §2.5）。
2. **`lead_owned >= 6` 角色抽取权重降档与单主控集中风险**：
   - 普通潜能页抽取角色 `1`（主控）的非指定命中概率为 $P(\text{lead}) = \frac{4w_1}{4w_1 + 3w_2 + 3w_3}$。当主控已持有普通潜能张数 `lead_owned >= 6`（注意区分于六协奏达标率 `c1`）时，其权重 $w_1$ 降至 `1`，此后实际命中主控的概率随两名援护的持有张数动态变化（例如两名援护各持 4 张时 $w_2=w_3=20$，$P(\text{lead}) = 4/124 = 3.23\%$；待两名援护均达 `>= 5` 张使 $w_2=w_3=1$ 后回升至 $4/10 = 40\%$；实机 10 局审计观测到的 `6/271 = 2.21%` 是特定援护状态分布下的经验混合比例）。
   - 因此，当预设将过多 `Lv6` 目标堆叠在主控一人身上（如 `light_dust_yemao_50` 同为 `must6=11`，但主控单人占 `8` 张必满），同在纯贪心策略 `v4_univ_pure` 下，其毕业率（`26/192 = 13.54%`，`unlk = 37.50%`）明显低于 `meta32` `must6=11` 分桶（`21/42 = 50.00%`，`unlk = 66.67%`）。
3. **预设配置机制提示**：在游戏内设置预设时，被标为 `Lv6` 的卡构成 T0 硬毕业门槛，而被标为 `Lv1～Lv5` 的次选卡既不会阻塞硬毕业判定，升至 `Lv2+` 后又可计入非必满可拆供给 `S` 为核心卡提供 `臻藏之酿` 拆级余量（玩家可根据自身对流派实战强度的需求自行权衡目标等级）。

---

## 5. 在线搜索熔断开关、可观测性遥测与安全配置

### 5.1 决策可观测性字段（排障必看）

为杜绝“表面显示联合模型激活，内部实际静默退回贪心却无法区分”的盲区，`joint_engine` 在单步返回字典、`online_search` 子字典及按局累计 `episode_stats` 中统一暴露以下遥测字段（可在 `debug/agent/` 日志或自检脚本中核查）：

| 字段名 | 含义与常见取值 |
| --- | --- |
| `search_configured` | 配置层面是否开启在线搜索（`config.json` `online_search.enabled=true` 且未设 `STELLA_ONLINE_SEARCH=0`） |
| `search_ready` | 在线搜索是否**真正就绪可用**（要求 `dll_loaded=True`、搜索器实例化成功且原生探针通过；`pure-py` 包下 `search_configured=True` 但 `search_ready=False`） |
| `dll_loaded` / `tiny_loaded` | `stella_sim_native.dll` 是否加载成功 / `0.55M` 滚演小网 `.npz` 是否加载成功 |
| `actual_backend` | 本步实际执行后端：`native_tiny`（C++17 + `0.55M` 小网滚演）、`f20_exact`（F20 末店精确求解）、`native_fused`（C++17 主网滚演）、`direct_joint`（F1～F18 或触发窗外常规主网直出）、`direct_joint_fallback`（缺 DLL 或搜索异常回退主网贪心）、`pure_potential_fallback`（主秘纹识别不全回退纯潜能） |
| `fallback_reason` | 未走在线搜索或发生降级时的明确原因（如 `""`、`outside_search_trigger_window`、`native_dll_unavailable`、`incomplete_main_discs`、`search_error:<ExcType>:<msg>`）；异常绝不静默吞没，首次回退即时记录并按局累计 |
| `concerto_status` | 秘纹协奏识别状态：`known`（3 张主秘纹与 6 组协奏完整）或 `unknown`（识别缺失，自动禁用联合毕业推断与精确修补，防 `0==0` 伪毕业） |

### 5.2 熔断开关与安全参数

1. **一键熔断关闭在线搜索（Kill-Switch）**：
   - 临时禁用：启动前设置环境变量 **`$env:STELLA_ONLINE_SEARCH = "0"`**；
   - 持久禁用：将 `joint_engine/config.json` 中的 `"online_search": { "enabled": false }`（禁用买音符设为 `"enable_shop_note_buying": false`，该掩码会同步贯穿根节点、`f20_exact` 内部 DP 与 C++ 后续商店滚演状态）。
2. **两项请勿改动的保护参数**：
   - 保持 `"enable_lookahead": false`（消融证实浅层 1 步展开会导致主战场毕业率回撤 `-3.1pp～-10.9pp`）；
   - 保持 `"allow_timeout_override": false`（超出软预算未完成推演时，绝不用截断估值覆盖主网动作）。

---

## 6. 快速自检与校验式一键物理回滚

### 6.1 使用 `<MaaStellaSora>` 嵌入式 Python 验证激活与 `search_ready` 状态

```powershell
$MAA = "<MaaStellaSora>"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:CUDA_VISIBLE_DEVICES = ""
$checkCode = @'
import pathlib, sys
root = pathlib.Path(sys.argv[1]) / "agent" / "custom"
sys.path.insert(0, str(root))
import climb_tower_neural.joint_engine as je
from climb_tower_neural.value_model import ValueModel
cfg = je.load_joint_config()
vm = ValueModel(root / "climb_tower_neural")
print(
    "profile:", cfg.get("model_profile"),
    "| joint_active:", getattr(vm, "joint_active", False),
    "| search_configured:", getattr(vm, "search_configured", False),
    "| search_ready:", getattr(vm, "search_ready", False),
    "| dll_available:", je.is_native_sim_available(),
    "| torch_loaded:", "torch" in sys.modules,
)
'@
$checkCode | & (Join-Path $MAA "python\python.exe") - $MAA
```

- 安装 `win-x64` 包并放好双权重时：预期 `joint_active: True`、`search_configured: True`、`search_ready: True`、`dll_available: True`、`torch_loaded: False`。
- 安装 `pure-py` 包时：预期 `joint_active: True`、`search_configured: True`、`search_ready: False`、`dll_available: False`、`torch_loaded: False`。

### 6.2 校验式一键物理回滚至原版 `git:e649527db59079ba7966c425bc27e7ea23a23cce`

**方式 A（使用 `scripts/install_dropin.py rollback`，推荐）**：

```powershell
$MAA = "<MaaStellaSora>"
& (Join-Path $MAA "python\python.exe") scripts\install_dropin.py rollback --maa-root $MAA
```

**方式 B（无本源码仓时的等效独立 PowerShell 回滚脚本）**：

以下脚本会先核对当前 7 个宿主文件均未在安装后被外部升级器或手动修改（匹配 `joint_engine\.installed_overlay.json` 或原版哈希，防止用旧版 `e649527` 备份误覆盖已升级的新版宿主），并校验 `$DST\backup_stock_*` 备份目录本身的 7 个 LF 归一化 SHA256 与原版 `git:e649527db59079ba7966c425bc27e7ea23a23cce` 完全一致，最后删除 `joint_engine\` 与包附带顶层说明文件、逐文件恢复并做二次哈希核验：

```powershell
$ErrorActionPreference = "Stop"
$MAA = "<MaaStellaSora>"
$FORCE_ROLLBACK = $false   # Set $true ONLY to force restore e649527 over external modifications
$DST = Join-Path $MAA "agent\custom\climb_tower_neural"

$STOCK_LF_HASHES = [ordered]@{
    "value_model.py"       = "f9bef356c81e7bbfeeef00b524e042fecf47c8de786ec8993f83f6a4dc60db92"
    "shop.py"              = "559bf8b94f1452371617f1df8dbb598c5407542b93e164109bdba97723e3f190"
    "maa_hook.py"          = "c0eb41b476221853b0c64f26fda8f0915d9602dd371def8d2a57d89fb46c8a51"
    "settlement_reader.py" = "3f2f9cb2401fece295430d76ec440707c0bb9fa93e471efb6d1a76e69596c666"
    "potential_adapter.py" = "f0726284d04246b7a477b4314bbd84fe64f2e647e5f5a47ae9670d447026f7ae"
    "observation.py"       = "2c345432c9c33d2469038605ee5c8a1b66542688a6a660f98b1fdae44d0b6ff5"
    "decision_log.py"      = "4d01915ec1c330935d0adfc2138d6041ae0c804b2dffba077ae009b35d711f8b"
}

function Get-LfSha256FromFile([string]$Path) {
    $Bytes = [System.IO.File]::ReadAllBytes($Path)
    $ms = New-Object System.IO.MemoryStream
    for ($i = 0; $i -lt $Bytes.Length; $i++) {
        if ($Bytes[$i] -eq 13 -and ($i + 1) -lt $Bytes.Length -and $Bytes[$i + 1] -eq 10) { continue }
        $ms.WriteByte($Bytes[$i])
    }
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        return ([BitConverter]::ToString($sha.ComputeHash($ms.ToArray()))).Replace("-", "").ToLowerInvariant()
    } finally {
        $sha.Dispose()
        $ms.Dispose()
    }
}

$JE = Join-Path $DST "joint_engine"
$MANIFEST_FILE = Join-Path $JE ".installed_overlay.json"
$MANIFEST_LF_HASHES = @{}
if (Test-Path $MANIFEST_FILE) {
    $mObj = Get-Content -Raw -Encoding UTF8 $MANIFEST_FILE | ConvertFrom-Json
    if ($null -ne $mObj.overlay_lf_sha256) {
        foreach ($f in $STOCK_LF_HASHES.Keys) {
            $val = $mObj.overlay_lf_sha256.$f
            if ($val) { $MANIFEST_LF_HASHES[$f] = ([string]$val).ToLowerInvariant() }
        }
    }
}

if (-not $FORCE_ROLLBACK) {
    $modifiedAfterInstall = @()
    foreach ($f in $STOCK_LF_HASHES.Keys) {
        $lf = Join-Path $DST $f
        if (-not (Test-Path $lf)) { continue }
        $lh = Get-LfSha256FromFile $lf
        $isStock = ($lh -eq $STOCK_LF_HASHES[$f])
        $isManifest = ($MANIFEST_LF_HASHES.ContainsKey($f) -and ($lh -eq $MANIFEST_LF_HASHES[$f]))
        if ((-not $isStock) -and (-not $isManifest)) {
            $modifiedAfterInstall += ("{0} (lf_sha256={1})" -f $f, $lh)
        }
    }
    if ($modifiedAfterInstall.Count -gt 0) {
        throw ("Rollback BLOCKED (modified_after_install; refusing to overwrite newer/modified host files with e649527 backup):`n  " + ($modifiedAfterInstall -join "`n  "))
    }
}

$candidates = @(Get-ChildItem -Path $DST -Directory -Filter "backup_stock_*" -ErrorAction SilentlyContinue | Sort-Object Name)
if ($candidates.Count -eq 0) {
    throw "No backup_stock_* directory found in: $DST"
}
$BAK = $candidates[0].FullName

# 1) Verify all 7 files in backup_stock_* match upstream git:e649527db590 LF-normalized SHA256s
foreach ($f in $STOCK_LF_HASHES.Keys) {
    $bf = Join-Path $BAK $f
    if (-not (Test-Path $bf)) { throw "Backup missing file: $bf" }
    $bh = Get-LfSha256FromFile $bf
    if ($bh -ne $STOCK_LF_HASHES[$f]) {
        throw "Backup file $bf LF_SHA256 ($bh) does not match git:e649527db590; aborting rollback."
    }
}

# 2) Remove joint_engine/ and root drop-in docs, restore all 7 stock files, and re-verify hashes
if (Test-Path $JE) {
    Remove-Item $JE -Recurse -Force
}
foreach ($doc in @("README_zh.md", "LICENSE", "THIRD_PARTY_NOTICES.md")) {
    $dp = Join-Path $DST $doc
    if (Test-Path $dp) { Remove-Item $dp -Force }
}
foreach ($f in $STOCK_LF_HASHES.Keys) {
    Copy-Item (Join-Path $BAK $f) (Join-Path $DST $f) -Force
    $lh = Get-LfSha256FromFile (Join-Path $DST $f)
    if ($lh -ne $STOCK_LF_HASHES[$f]) {
        throw "Post-rollback verification failed for $f ($lh)"
    }
}
Write-Host "[OK] Restored all 7 stock files (git:e649527db590) from $BAK and cleaned joint_engine/."
```
