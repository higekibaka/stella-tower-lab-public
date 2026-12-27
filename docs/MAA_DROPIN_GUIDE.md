# 旧版 MaaStellaSora 安装指南（`v1.10.2` / `git:e649527`）

这份指南面向想在旧版 `<MaaStellaSora>` 里试用 **Stella Tower Lab v4** 的玩家和维护者。整套适配包不依赖 PyTorch，只用 `<MaaStellaSora>` 自带的嵌入式 Python 3.10+ 和 `numpy`，支持先验哈希备份、一键切回原版 `cadenza_v2` 或完整还原回原版文件。

> [!WARNING]
> **仅限旧版 `MaaStellaSora v1.10.2`（`git:e649527`）**：上游 `v1.13.0+` 已经原生内置了潜能＋协奏联合模型并重构了 `value_model.py` 等模块，**别把这个包安装到 `v1.13.0+` 上**（安装器的哈希校验会自动拦住）。面向 `v1.13.0+` 的后续贡献见 [UPSTREAM_FEEDBACK_DRAFTS.md](UPSTREAM_FEEDBACK_DRAFTS.md)。

安装前先看清四件事：
1. **只在国服测过**：所有实机测试都在**国服 2.0.0 Windows x64 客户端**完成；**日服（JP）还没验证过**，没核对事件映射和识别规则前先别用在日服。
2. **基线版本要求**：包里含 7 个基于 `MaaStellaSora` MIT 基线 **`git:e649527db59079ba7966c425bc27e7ea23a23cce`**（简称 `git:e649527`）改过的宿主文件。下面的安装器和 PowerShell 脚本会在覆盖前按 LF 归一化（兼容 LF 和 CRLF）核对原版 SHA256，并在装完后写入 `joint_engine/.installed_overlay.json`；不管首次安装还是重装/还原，只要发现宿主文件被升级或改过，就会直接报错停下来。
3. **纯贪心和开搜索差别很大**：Windows x64 推荐下 `win-x64` 包（内置 `stella_sim_native.dll`），配 `0.55M` 小网走 `v4_univ_tiny_500ms`（留出集 `meta32 5/15` `N=192` 对上是 **`67/192 = 34.90%`**，比原版 `50/192 = 26.04%` 高 `+8.85pp`，双尾 McNemar `p=0.0186`）。如果用无 DLL 的 `pure-py` 包或关掉搜索，会自动回退到约 `3.6～3.8 ms` 纯 NumPy 贪心；注意纯贪心下 `meta32 (5/15)` 是 `v2_univ_pure`（`55/192 = 28.65%`）比 `v4_univ_pure`（`48/192 = 25.00%`）更高。
4. **单队权重别跨队用**：`light_dust_special` 和 `light_dust_afk` 只训了光尘沙一图流（`cap=68`），换去打其他队伍成绩掉得厉害（夜猫咪 50 潜纯贪心只有 `9/192 = 4.69%`）。多队日常请用 `universal`。

---

## 1. 下载、备份与安装

### 1.1 从 GitHub Releases `v4.0.0` 下载

完整文件清单见 [RELEASE_MANIFEST_v4.0.0.md](RELEASE_MANIFEST_v4.0.0.md)：

1. **适配代码包（二选一）**：
   - `stella-maa-dropin-v4.0.0-win-x64.zip`（`23` 项，推荐：含 `joint_engine/*`、CI 编译的 `stella_sim_native.dll`、7 个基于 `git:e649527` 的宿主覆盖文件，以及 `README_zh.md`、`LICENSE`、`THIRD_PARTY_NOTICES.md`）
   - `stella-maa-dropin-v4.0.0-pure-py.zip`（`22` 项：不含 `stella_sim_native.dll`，其余同上）
2. **模型权重 `.npz`（按需下载并核对 SHA256）**：

| 权重文件 | 大小 | SHA256 | 下载建议 |
| --- | ---: | --- | --- |
| `stella_universal_joint_v4.npz` | 36,445,706 B (34.76 MB) | `016c68f863ed65245a6833917d7d259c4f298363bc5ef6a36d139583888eec48` | **通用必下（`universal` 主网）** |
| `stella_rollout_tiny_univ_v4.npz` | 2,246,194 B (2.14 MB) | `8c1071637890c19c3d1bc8bd6699b0cb1ccbfe6f7cc35c9b673a68af01868d7a` | **通用必下（`universal` `0.55M` 小网）** |
| `stella_light_dust_rsi_v4.npz` | 36,427,222 B (34.74 MB) | `7743a133cee9b95a34beb722a29a0315a49c167f64ea862355e2b7272b4ec28f` | 可选：只刷光尘沙一图流时下载 |
| `stella_rollout_tiny_ld_v4.npz` | 2,246,182 B (2.14 MB) | `d8c06e9ba9ac06bdac09315de33b876cc714fafba2c75726365d75c38bb449fc` | 可选：只刷光尘沙一图流时下载 |

```powershell
# 下载后核对权重 SHA256
Get-FileHash .\stella_universal_joint_v4.npz -Algorithm SHA256
```

### 1.2 预检、备份并解压

别用固定备份目录配 `Copy-Item -Force` 反复覆盖（第二次会把已改文件盖进原版备份里，后面就没法还原了），也别在不清空旧 `joint_engine/` 的情况下跨包覆盖解压（从 `win-x64` 切到 `pure-py` 会残留旧 `.dll`）。

**方式 A（有本源码仓，推荐直接跑 `scripts/install_dropin.py`）**：

```powershell
$MAA = "<MaaStellaSora>"
# 1) 预检 7 个宿主文件是否为原版 git:e649527
& (Join-Path $MAA "python\python.exe") scripts\install_dropin.py check --maa-root $MAA

# 2) 备份到 <MaaStellaSora>\agent\custom\climb_tower_neural\backup_stock_<timestamp>、清空旧 joint_engine/ 并解压
& (Join-Path $MAA "python\python.exe") scripts\install_dropin.py install --maa-root $MAA --zip .\stella-maa-dropin-v4.0.0-win-x64.zip
```

**方式 B（只下载了 `.zip` 包、没克隆仓库时用 PowerShell 5.1+ 脚本）**：

`git:e649527db59079ba7966c425bc27e7ea23a23cce` 下 7 个原版宿主文件的 SHA256 对照表（`install_dropin.py` 和下面脚本都先做 `CRLF -> LF` 归一化，所以 LF 和 Windows CRLF 签出都能认）：

| 宿主文件名 | 原版 SHA256（LF / Git Blob，`eol=lf`） | 原版 SHA256（Windows CRLF，`autocrlf=true`） |
| --- | --- | --- |
| `value_model.py` | `f9bef356c81e7bbfeeef00b524e042fecf47c8de786ec8993f83f6a4dc60db92` | `209342b1b1c17b6983cd39d1f0ad8d29c4b040d1515a2c0448705842224140b1` |
| `shop.py` | `559bf8b94f1452371617f1df8dbb598c5407542b93e164109bdba97723e3f190` | `ffea8550d2ebe7e77ef5d6ba6728e60b3f29c5c88af730d8784409f6a713e90b` |
| `maa_hook.py` | `c0eb41b476221853b0c64f26fda8f0915d9602dd371def8d2a57d89fb46c8a51` | `039d92ae67d15cb5bd26444572b220da90e04163e9991247ad5a75ae5e2a25df` |
| `settlement_reader.py` | `3f2f9cb2401fece295430d76ec440707c0bb9fa93e471efb6d1a76e69596c666` | `39977152b0b15bfdeb478e88d48a759d50bc4c9447434dd0a3c6925653d41b0d` |
| `potential_adapter.py` | `f0726284d04246b7a477b4314bbd84fe64f2e647e5f5a47ae9670d447026f7ae` | `d70a2542b5b8b317fca5da6438bec38fcd400ff03b190c09eec827894f5bce58` |
| `observation.py` | `2c345432c9c33d2469038605ee5c8a1b66542688a6a660f98b1fdae44d0b6ff5` | `eef59432b011978e6861a3af5e4ce114d0f0fb54bdc986983a85af23d6d10e2f` |
| `decision_log.py` | `4d01915ec1c330935d0adfc2138d6041ae0c804b2dffba077ae009b35d711f8b` | `a0012cfaa550af9c071b45ad863e697d4c8fe5e04c50defbe1a100f157d49652` |

下面脚本和 `scripts/install_dropin.py` 用同样的备份目录（`<MaaStellaSora>\agent\custom\climb_tower_neural\backup_stock_<timestamp>`）和安装记录（`joint_engine\.installed_overlay.json`），两边可以混着用：
1. 先按 LF 归一化检查 7 个宿主文件的 SHA256：
   - **全是原版 `stock`** → 如果还没有验过哈希的 `backup_stock_*`，就新建一个带时间戳的备份目录；
   - **已经装过，且 7 个文件都匹配 `.installed_overlay.json` 或当前 `.zip`** → 识别为重装或 `win-x64 ↔ pure-py` 切包，**跳过备份**；
   - **有文件对不上（比如后来升级过客户端或手动改过 `shop.py`）** → 直接报错停下，不覆盖你的改动；
2. 解压前先删掉旧的 `joint_engine/`，防止残留旧 `stella_sim_native.dll`；
3. 解压并写入 `joint_engine\.installed_overlay.json`。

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
├── joint_engine/                      # 每次安装前先清空再展开，防止残留旧 DLL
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

## 2. 档位切换（`model_profile`）与成绩对照

打开 `<MaaStellaSora>/agent/custom/climb_tower_neural/joint_engine/config.json`，改顶层 `"model_profile"` 就会同步切换对应的主网、滚演小网和搜索参数（未跑过搜索的项标为 `—`）：

| `model_profile` | 绑定的主网 + 小网 | 搜索预设 | 实机嵌入式 Py3.12 延迟（F10 店 / F19 搜索 / F20 精确） | 纯贪心 `greedy`（无 DLL / `pure-py`） | 在线搜索 `search`（`win-x64` + 小网） |
| --- | --- | --- | --- | --- | --- |
| **`universal`**（默认推荐） | `stella_universal_joint_v4.npz` + `stella_rollout_tiny_univ_v4.npz` | `v4_tiny_500ms` | `4.64 ms` / `25.06 ms` / `15.76 ms` | `meta32 5/15`: `25.00%` (`48/192`)<br>`meta32 0/0`: **`4.69%`** (`9/192`)<br>`yemao_50 5/15`: **`13.54%`** (`26/192`) | `meta32 5/15` (`500ms`): **`34.90%`** (`67/192`)<br>`meta32 0/0`: `—`（未跑搜索）<br>`yemao_50 5/15`: `—`（未跑搜索） |
| **`light_dust_special`** | `stella_light_dust_rsi_v4.npz` + `stella_rollout_tiny_ld_v4.npz` | `v4_tiny_500ms` | `4.30 ms` / `23.95 ms` / `15.04 ms` | `light_dust 5/15`: `54.69%` (`105/192`)<br>`yemao_50 5/15`（反例）: `4.69%` | `light_dust 5/15` (`500ms`): **`65.62%`** (`126/192`) |
| **`light_dust_afk`** | `stella_light_dust_rsi_v4.npz` + `stella_rollout_tiny_ld_v4.npz` | `v4_tiny_2ply_afk_2000ms` | `3.96 ms` / `180.12 ms` / `14.66 ms` | `light_dust 5/15`: `54.69%` (`105/192`) | `light_dust 5/15` (`2-ply 2000ms`): **`67.19%`** (`129/192`) |
| **`cadenza_v2`** | 原版 `models/v2.npz` | 关闭（`off`） | `1.44 ms` / `1.27 ms` | `meta32 5/15`: `26.04%` (`50/192`)<br>`light_dust 5/15`: `35.94%` (`69/192`) | —（纯潜能基线，不开联合逻辑） |

其他队伍别选 `light_dust_special` 或 `light_dust_afk`，这两个档共用光尘沙单队主网，换队会掉得很厉害（夜猫咪 50 潜跌到 `9/192 = 4.69%`）。多队日常保持 `"universal"`；想临时换档可以在启动前设 `$env:STELLA_JOINT_PROFILE = "light_dust_special"`。

另外两点实现细节：`500 ms`（和 `2000 ms`）是软时间预算（C++ `steady_clock` 提前退出，`f20_exact` 状态上限 `max_states=20,000`）；1-ply 搜索用初筛加补采样拼样本做启发式筛选，`f20_exact` 末店按期望总分 `R`（`ValTuple = (q_reward, p_grad, p_must6, p_c1)` 字典序）择优。

---

## 3. 四档道具模式与第 11 层早退日志

改 `joint_engine/config.json` 里的 `"pot_budget"`（臻藏之酿，`0..5`）和 `"note_budget"`（万籁之音，`0..15`），**同一套 `.npz` 会直接切换打法，不用换权重**（填越界值或布尔值会在初始化时报错）：

| 道具模式 | `pot_budget`（臻藏之酿） | `note_budget`（万籁之音） | 适用场景 |
| --- | :---: | :---: | --- |
| **纯裸凹 (`0/0`)** | `0` | `0` | 不用修改道具（推荐配合 `universal`） |
| **仅用臻藏之酿 (`5/0`)** | `5` | `0` | 只调潜能，音符靠局内刷 |
| **仅用万籁之音 (`0/15`)** | `0` | `15` | 潜能裸凹，靠万籁补齐 6 协奏 |
| **双道具全开 (`5/15`，默认)** | `5` | `15` | 臻藏 + 万籁全开，最大化毕业率 |

- **结算中文修补清单**：`"print_postrun_plan": true` 时，结算会在日志里打印一行可照抄的加减清单并存到 `logs/last_postrun_plan.txt`；万籁按 `(lv1_count, weighted_extra, -moved)` 优先保 6 条 Lv1 协奏，臻藏会对比不拆级和锁必满候选。主秘纹不到 3 张或协奏不到 6 组时标 `unknown`，不瞎出结论。
- **第 11 层早退建议（只打日志）**：默认 `"early_reset": { "enabled": false }`。改成 `true`（可调 `"floor": 11`、`"threshold": 0.05～0.10`）后，只在预测毕业率低于阈值时打一条 **`[早退建议]` 日志**，**不会自动退出或重开**。

---

## 4. `must6` 分桶参考（为什么高 `must6` 难毕业）

下表来自留出集 `meta32_all_elements`（32 支不同队伍 × 6 轮 = `192` 局，`5/15`）。不同桶的阵容、主控集中度和次选目标都不同，只当跨队参考，不是同一支队改低目标等级的保证收益：

| `must6` 分桶（硬目标级数） | 队伍数 / 对局数 `N` | 原版 `cadenza_v2_pure`（`k/N`, `95% Wilson CI`） | **v4 `universal` 搜索档 `v4_univ_tiny_500ms`**（`k/N`, `95% Wilson CI`） | 同桶补充 |
| --- | --- | --- | --- | --- |
| **`must6 = 10`**（`60` 级） | 3 队 / `N=18` | `10/18 = 55.56%` (`[33.72%, 75.44%]`) | **`14/18 = 77.78%`** (`[54.79%, 91.00%]`) | 纯贪心 `v4_univ_pure`: `7/18 = 38.89%` (`v2_univ_pure` `14/18`)；单队光尘沙专精 500ms `126/192 = 65.62%` (`[58.66%, 71.98%]`) |
| **`must6 = 11`**（`66` 级） | 7 队 / `N=42` | `20/42 = 47.62%` (`[33.36%, 62.28%]`) | **`28/42 = 66.67%`** (`[51.55%, 78.99%]`) | 纯贪心 `v4_univ_pure`: `21/42 = 50.00%` (`[35.53%, 64.47%]`)；同为纯贪心 `v4_univ_pure`，主控塞 8 张必满的 `yemao_50` (`N=192`) 为 `26/192 = 13.54%` (`[9.41%, 19.10%]`) |
| **`must6 = 12`**（`72` 级） | 10 队 / `N=60` | `19/60 = 31.67%` (`[21.31%, 44.23%]`) | **`20/60 = 33.33%`** (`[22.73%, 45.94%]`) | 纯贪心 `v4_univ_pure`: `18/60 = 30.00%` (`[19.90%, 42.51%]`) |
| **`must6 = 13`**（`78` 级） | 12 队 / `N=72` | `1/72 = 1.39%` (`[0.25%, 7.46%]`) | **`5/72 = 6.94%`** (`[3.00%, 15.25%]`) | 2-Ply 档 `6/72 = 8.33%` (`[3.88%, 17.01%]`)；`72` 局里 `34` 未全解锁、`33` 已解锁未满、`5` 毕业 |
| **合并桶 `10～12`** | 20 队 / `N=120` | `49/120 = 40.83%` (`[32.46%, 49.78%]`) | **`62/120 = 51.67%`** (`[42.81%, 60.42%]`) | 配对 `27W/14L`，双尾 McNemar `p=0.0596` |
| **全集 `10～13` 汇总** | 32 队 / `N=192` | `50/192 = 26.04%` (`[20.35%, 32.68%]`) | **`67/192 = 34.90%`** (`[28.51%, 41.87%]`) | 配对 `32W/15L`，双尾 McNemar `p=0.0186` |

简单说有三个原因（完整推导和明细表见 [BENCHMARKS.md](BENCHMARKS.md) §2.5）：
1. **有效等级 `pot_eff` 会把非目标卡截成 0，但真实总等级 `L` 其实更高**：例如光尘沙 `pot_eff` 均值 `63.33`，真实总级数 `L` 均值是 `68.30`；`meta32` 四桶 `L` 均值 `70.83 / 72.19 / 73.63 / 74.42`（`60～82` 级）。20 层战斗常见金币封顶值 `4,430` 币（`4,180` + 最多 `5×50`，单次触发概率上限 `100/101`）。但「臻藏之酿」只能把非必满卡最低拆到 `Lv1`，在 `must6=13` 的 `33` 局已全解锁未满对局里，有 **`25` 局缺口 `D > 5`**，另有 **`8` 局 `D <= 5` 但可拆供给 `S < D`**（其中 7 局 `L` 已达 `78～80` 级，场均 `S` 只有 `2.82` 级）。
2. **`lead_owned >= 6` 抽卡降权**：主控持有张数满 6 后权重 $w_1$ 降为 `1`，非指定命中概率 $4w_1/(4w_1+3w_2+3w_3)$ 会随两援护持有张数动态变化（两援护各 4 张时为 `3.23%`，都 ≥5 张后回到 `40%`，实机混合观测 `6/271 = 2.21%`），所以单主控塞 8 张必满的 `yemao_50` 很难齐卡。
3. **预设摆放参考**：标 `Lv6` 的卡决定毕业门槛；标 `Lv1～Lv5` 的次选卡不卡毕业，升到 `Lv2+` 还能当拆级供体。具体怎么配看自己对战斗伤害的取舍。

---

## 5. 日志排查字段与关闭开关

### 5.1 排查用字段

为了方便确认当前到底走了在线搜索还是退回了贪心，`joint_engine` 在单步返回、`online_search` 和按局 `episode_stats` 里统一输出这些字段：

| 字段名 | 含义与常见取值 |
| --- | --- |
| `search_configured` | 配置上是否打开在线搜索（`config.json` `online_search.enabled=true` 且没设 `STELLA_ONLINE_SEARCH=0`） |
| `search_ready` | 在线搜索是否真的就绪（需要 `dll_loaded=True`、搜索器初始化并探针通过；`pure-py` 包下会是 `False`） |
| `dll_loaded` / `tiny_loaded` | `stella_sim_native.dll` 是否加载成功 / `0.55M` 小网是否加载成功 |
| `actual_backend` | 实际走的后端：`native_tiny`（C++17 + 小网）、`f20_exact`（F20 末店精确）、`native_fused`（C++17 主网）、`direct_joint`（常规主网直出）、`direct_joint_fallback`（缺 DLL 或出错回退贪心）、`pure_potential_fallback`（秘纹不全回退纯潜能） |
| `fallback_reason` | 降级原因（`""`、`outside_search_trigger_window`、`native_dll_unavailable`、`incomplete_main_discs`、`search_error:<ExcType>:<msg>`） |
| `concerto_status` | `known`（3 张主秘纹和 6 组协奏齐了）或 `unknown`（识别不全，禁用联合毕业推断防 `0==0` 误判） |

### 5.2 关闭开关与建议保持不变的项

1. **关掉在线搜索**：启动前设 **`$env:STELLA_ONLINE_SEARCH = "0"`**，或者把 `joint_engine/config.json` 的 `"online_search": { "enabled": false }`（关掉商店买音符设 `"enable_shop_note_buying": false`，根节点、`f20_exact` 和 C++ 滚演都会同步生效）。
2. **两个建议别改的项**：`"enable_lookahead": false`（浅层 1 步展开实测掉 `-3.1pp～-10.9pp`）；`"allow_timeout_override": false`（超出软预算时不拿截断结果覆盖主网动作）。

---

## 6. 自检与还原回原版 `git:e649527`

### 6.1 用嵌入式 Python 自检激活状态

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

### 6.2 校验并还原回原版 `git:e649527db59079ba7966c425bc27e7ea23a23cce`

**方式 A（用 `scripts/install_dropin.py rollback`，推荐）**：

```powershell
$MAA = "<MaaStellaSora>"
& (Join-Path $MAA "python\python.exe") scripts\install_dropin.py rollback --maa-root $MAA
```

**方式 B（无本源码仓时的 PowerShell 还原脚本）**：

下面脚本会先核对 7 个宿主文件没有在安装后被改过（防止拿旧 `e649527` 备份盖掉新版），再检查 `$DST\backup_stock_*` 里 7 个文件的 LF 归一化 SHA256 是否和原版一致，最后删掉 `joint_engine\` 和说明文件、逐个恢复并再验一次哈希：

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
