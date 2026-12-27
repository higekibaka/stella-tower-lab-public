# Third-Party Notices & Attributions

This repository (`Stella Tower Lab`) is distributed under the **MIT License** (see [LICENSE](LICENSE)).
It builds directly upon upstream open-source research, pretrained value checkpoints, game rule specifications, and runtime integration contracts from the following MIT-licensed projects.

---

## 1. StellaSora-Tower-Research (`Cadenza-II`)

- **Project**: [dango636/StellaSora-Tower-Research](https://github.com/dango636/StellaSora-Tower-Research)
- **License**: MIT (`SPDX-License-Identifier: MIT`)
- **Copyright**: `Copyright (c) 2026 dango636`
- **Upstream Provenance Identifiers**:
  - **Repository Reference Commit** (`git:1d1946b3375849b318bed79cc43c0f3d69470802`): Game rule documentation (`Background/StateSpace.md`, `Background/NoteStateSpace.md`; note that in this repository layout the rule catalog was reorganized under `Research/data/NoteRules.json`).
  - **Pretrained Checkpoint** (`release:cadenza-ii/asset-775986462`, `Cadenza-II.pt`):
    - Source checkpoint SHA256: `083f54d5408fe4d13d67e3d7c225ffa8db6a2555b88486e2d7f73c4855f64de4`
  - **Frozen Trainer Release Archive** (`release:cadenza-ii/asset-775987176`, `Cadenza-II-trainer.zip`, internal archive root `Cadenza-II/`):
    - Archive SHA256: `391ec9878e39713b6ccf0d155aff7015264e0687bc5b4671c5acc2267785e906`
    - All **39** bundled `Cadenza-II` files in §3.1 (`data/NoteRules.json`, extracted from `Cadenza-II/ReverseEngineering/data/NoteRules.json` with non-runtime build-host metadata keys removed) and §3.2 (`stellalab/_vendor/{integrated_r3,stella}/**`, extracted from `Cadenza-II/NeuralNetwork/trainer/**`) originate from this frozen release archive.
  - **MaaStellaSora Pure-NumPy Export** (`models/v2.npz`):
    - File SHA256: `fddfdad9b82757e1c4f7bff367d2597517e0b4bfbe5b72332465719c9904d4dd`
    - Parameter SHA256: `98b28c751af6c564588ebc51c0e2481b36e6634c1043281a30cae55b3c392c1e`
- **Derivative Scope**:
  - Pure-potential state/action representation (`958`-dim pure feature contract), simulator mechanics, and `Cadenza-II` value trunk used to warm-start the v4 conditioned joint Potential + Note + Concerto decision models (`stella_universal_joint_v4.npz`, `stella_light_dust_rsi_v4.npz`) and distilled `0.55M` rollout models.
  - Game rule specifications (`git:1d1946b3375849b318bed79cc43c0f3d69470802:Background/{StateSpace,NoteStateSpace}.md`) and frozen trainer rule catalog (`release:cadenza-ii/asset-775987176:Cadenza-II/ReverseEngineering/data/NoteRules.json`).

```text
MIT License

Copyright (c) 2026 dango636

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. MaaStellaSora

- **Project**: [MaaStellaSora/MaaStellaSora](https://github.com/MaaStellaSora/MaaStellaSora)
- **License**: MIT (`SPDX-License-Identifier: MIT`)
- **Copyright**:
  - `Copyright (c) 2024 MaaXYZ`
  - `Copyright (c) 2025 MaaStellaSora`
- **Reference Commit**: `git:e649527db59079ba7966c425bc27e7ea23a23cce` (short `git:e649527`; exact baseline for all **24** bundled `MaaStellaSora` files in §3.3, §3.4, and §3.5)
- **Integration & Reference Scope**:
  - Runtime plugin/drop-in interface for `agent/custom/climb_tower_neural/` (`value_model.py`, `NoteRuntime`, `PublicState`, shop/event observation schemas, and CN 2.0.0 live event visibility rules).

```text
MIT License

Copyright (c) 2024 MaaXYZ
Copyright (c) 2025 MaaStellaSora

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 3. Bundled MIT Upstream Data & Critic Files

<!-- BUNDLED_UPSTREAM_FILES_START -->
This repository bundles **63 minimal MIT-licensed upstream files** from the two upstream projects above so that the repository is fully self-contained for zero-PyTorch inference, simulation, testing, and drop-in packaging (including stock `MaaStellaSora` host activation) without vendoring full upstream repositories or binary checkpoints.

**Provenance & line-ending notation**:
- `release:cadenza-ii/asset-775987176:<archive-path>` denotes a file extracted from the `dango636/StellaSora-Tower-Research` `cadenza-ii` Release frozen trainer archive (`Cadenza-II-trainer.zip`, asset `775987176`, SHA256 `391ec9878e39713b6ccf0d155aff7015264e0687bc5b4671c5acc2267785e906`).
- `git:e649527:<repo-path>` denotes a file from `MaaStellaSora/MaaStellaSora` commit `e649527db59079ba7966c425bc27e7ea23a23cce`.
- Line-ending note: `Upstream SHA256 (first 16)` digests in §3.1～§3.4 are recorded against the verbatim upstream archive / Windows checkout bytes, whereas this repository's `.gitattributes` (`* text=auto eol=lf`) normalizes working-tree text line endings to LF on Git checkout. In §3.5 below, both LF-normalized (Git blob / `eol=lf`) and Windows CRLF full 64-character SHA256 digests are listed for the 7 stock host files, and `scripts/install_dropin.py` accepts both.

**Adaptation summary (53 verbatim, 10 adapted)**:
- **1 metadata-stripping adaptation** under `data/`:
  - `data/NoteRules.json`: removes non-runtime top-level build-host metadata keys (`"reviewed_pr"`, `"sources"`) at the upstream author's request; all remaining keys and rule data are kept unchanged from the original upstream file (pre-removal upstream SHA256 prefix `afd808078db3c404`).
- **2 minimal path-resolution adaptations** under `stellalab/_vendor/stella/`:
  - `stellalab/_vendor/stella/note_rules.py`: resolves the default `NoteRules.json` path via `STELLA_NOTE_RULES_PATH` or repo-local `data/NoteRules.json` (instead of an external checkout path).
  - `stellalab/_vendor/stella/joint_current/contract.py`: resolves repo-local `data/NoteRules.json` and tolerates absent `Background/*.md` documentation files.
- **7 host-integration adaptations** under `maa_dropin/host_overlay/` (baseline `MaaStellaSora` `git:e649527`): `value_model.py`, `shop.py`, `maa_hook.py`, `settlement_reader.py`, `potential_adapter.py`, `observation.py`, and `decision_log.py` wire `joint_engine` activation, `BUY_NOTE`, runtime configuration, observability fields, and post-run settlement advice into `MaaStellaSora`.
- All remaining **53 files** are bundled verbatim from their upstream MIT sources (unmodified except for Git LF line-ending normalization as noted above).

### 3.1 `dango636/StellaSora-Tower-Research` (`Cadenza-II`) — Static Rule Data (1 file)

License: `MIT` (`Copyright (c) 2026 dango636`)

> Provenance clarification: `data/NoteRules.json` is derived from `Cadenza-II/ReverseEngineering/data/NoteRules.json` (full upstream SHA256 `afd808078db3c404893526df35e536aaffac4f460f307b077e33eb7767f41c2c`) inside the `cadenza-ii` Release frozen trainer archive (`asset-775987176`) so that rule IDs match the vendored `Cadenza-II` trainer runtime in §3.2; only the non-runtime top-level keys `"reviewed_pr"` and `"sources"` are removed (at the upstream author's request), leaving the rule body unchanged. In the upstream repository commit `git:1d1946b3375849b318bed79cc43c0f3d69470802`, the rule catalog directory was reorganized to `Research/data/NoteRules.json`.

| Local Path in This Repository | Upstream Provenance & Path | Status | Upstream SHA256 (first 16) |
| --- | --- | --- | --- |
| `data/NoteRules.json` | `release:cadenza-ii/asset-775987176:Cadenza-II/ReverseEngineering/data/NoteRules.json` | Adapted (metadata keys removed; rule body matches upstream `afd808078db3c404`) | `afd808078db3c404` |

### 3.2 `dango636/StellaSora-Tower-Research` (`Cadenza-II`) — Vendored Trainer & Simulator Runtime (38 files)

License: `MIT` (`Copyright (c) 2026 dango636`)

| Local Path in This Repository | Upstream Provenance & Path | Status | Upstream SHA256 (first 16) |
| --- | --- | --- | --- |
| `stellalab/_vendor/integrated_r3/__init__.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/integrated_r3/__init__.py` | Verbatim | `15f6c77de3739d55` |
| `stellalab/_vendor/integrated_r3/stella/__init__.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/integrated_r3/stella/__init__.py` | Verbatim | `37bd988b8f1d80ae` |
| `stellalab/_vendor/integrated_r3/stella/checkpoint_selection.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/integrated_r3/stella/checkpoint_selection.py` | Verbatim | `69e0adcda0a5e202` |
| `stellalab/_vendor/integrated_r3/stella/environment.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/integrated_r3/stella/environment.py` | Verbatim | `323d05138f64ee7c` |
| `stellalab/_vendor/integrated_r3/stella/features.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/integrated_r3/stella/features.py` | Verbatim | `dc0f173bc45a5c2a` |
| `stellalab/_vendor/integrated_r3/stella/fit.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/integrated_r3/stella/fit.py` | Verbatim | `c64a8effd991385b` |
| `stellalab/_vendor/integrated_r3/stella/fit_diagnostics.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/integrated_r3/stella/fit_diagnostics.py` | Verbatim | `901d0e55324e08d1` |
| `stellalab/_vendor/integrated_r3/stella/fit_torch.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/integrated_r3/stella/fit_torch.py` | Verbatim | `f23bb37ada3f15ba` |
| `stellalab/_vendor/integrated_r3/stella/indexing.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/integrated_r3/stella/indexing.py` | Verbatim | `e509ed6275a73c01` |
| `stellalab/_vendor/integrated_r3/stella/network.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/integrated_r3/stella/network.py` | Verbatim | `5ee4b39f727fb192` |
| `stellalab/_vendor/integrated_r3/stella/preset_catalogue.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/integrated_r3/stella/preset_catalogue.py` | Verbatim | `84105f13f2d49c1b` |
| `stellalab/_vendor/integrated_r3/stella/presets.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/integrated_r3/stella/presets.py` | Verbatim | `9048306b59a0df92` |
| `stellalab/_vendor/integrated_r3/stella/structured_network.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/integrated_r3/stella/structured_network.py` | Verbatim | `cedd3c55eb01e35e` |
| `stellalab/_vendor/integrated_r3/stella/value_architecture_absolute.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/integrated_r3/stella/value_architecture_absolute.py` | Verbatim | `49aa62092a51eafd` |
| `stellalab/_vendor/integrated_r3/stella/value_architecture_features.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/integrated_r3/stella/value_architecture_features.py` | Verbatim | `2fbe6458f5d5ff13` |
| `stellalab/_vendor/integrated_r3/stella/value_architecture_high.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/integrated_r3/stella/value_architecture_high.py` | Verbatim | `da907d8f3328c55b` |
| `stellalab/_vendor/integrated_r3/stella/value_architecture_models.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/integrated_r3/stella/value_architecture_models.py` | Verbatim | `b76150c4015e628c` |
| `stellalab/_vendor/integrated_r3/stella/value_architecture_transfer.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/integrated_r3/stella/value_architecture_transfer.py` | Verbatim | `89832cc9df56a615` |
| `stellalab/_vendor/integrated_r3/stella/vendor/__init__.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/integrated_r3/stella/vendor/__init__.py` | Verbatim | `5b1a58b0471ba733` |
| `stellalab/_vendor/integrated_r3/stella/vendor/stella_sim.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/integrated_r3/stella/vendor/stella_sim.py` | Verbatim | `51e1157bc517bd93` |
| `stellalab/_vendor/stella/__init__.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/stella/__init__.py` | Verbatim | `37bd988b8f1d80ae` |
| `stellalab/_vendor/stella/joint_current/__init__.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/stella/joint_current/__init__.py` | Verbatim | `ebd8d18705430a7d` |
| `stellalab/_vendor/stella/joint_current/contract.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/stella/joint_current/contract.py` | Adapted (path resolution) | `48e2b5d163ff635c` |
| `stellalab/_vendor/stella/joint_current/inputs.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/stella/joint_current/inputs.py` | Verbatim | `0c6a6a5e55894f02` |
| `stellalab/_vendor/stella/joint_current/loadouts.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/stella/joint_current/loadouts.py` | Verbatim | `5cfacc1e7a66bee3` |
| `stellalab/_vendor/stella/joint_current/note_belief.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/stella/joint_current/note_belief.py` | Verbatim | `f5f5ae7b09281986` |
| `stellalab/_vendor/stella/joint_current/note_kernel.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/stella/joint_current/note_kernel.py` | Verbatim | `1508af9bd1860513` |
| `stellalab/_vendor/stella/joint_current/observation_fields.json` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/stella/joint_current/observation_fields.json` | Verbatim | `8716cdd96fd0dc73` |
| `stellalab/_vendor/stella/joint_current/observation_inputs.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/stella/joint_current/observation_inputs.py` | Verbatim | `bcddc428181891df` |
| `stellalab/_vendor/stella/joint_current/world.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/stella/joint_current/world.py` | Verbatim | `3f3920be7765a8b7` |
| `stellalab/_vendor/stella/joint_current/world_aux.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/stella/joint_current/world_aux.py` | Verbatim | `7e0f1b7ab66720af` |
| `stellalab/_vendor/stella/note_rules.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/stella/note_rules.py` | Adapted (path resolution) | `a5f791e83cd73369` |
| `stellalab/_vendor/stella/preset_catalogue.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/stella/preset_catalogue.py` | Verbatim | `8141638f7f8082db` |
| `stellalab/_vendor/stella/presets.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/stella/presets.py` | Verbatim | `9048306b59a0df92` |
| `stellalab/_vendor/stella/value_training/__init__.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/stella/value_training/__init__.py` | Verbatim | `11a95f2aa567fd07` |
| `stellalab/_vendor/stella/value_training/model_inputs.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/stella/value_training/model_inputs.py` | Verbatim | `6278ac71bf01f78c` |
| `stellalab/_vendor/stella/value_training/model_medium.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/stella/value_training/model_medium.py` | Verbatim | `4e40757fc16b152f` |
| `stellalab/_vendor/stella/value_training/model_tail.py` | `release:cadenza-ii/asset-775987176:Cadenza-II/NeuralNetwork/trainer/stella/value_training/model_tail.py` | Verbatim | `991456a361ea408c` |

### 3.3 `MaaStellaSora/MaaStellaSora` (`git:e649527`) — Static Rule & Name Catalogs (4 files)

License: `MIT` (`Copyright (c) 2024 MaaXYZ`, `Copyright (c) 2025 MaaStellaSora`)

| Local Path in This Repository | Upstream Provenance & Path | Status | Upstream SHA256 (first 16) |
| --- | --- | --- | --- |
| `data/maa/note_rules.json` | `git:e649527:agent/custom/climb_tower_neural/data/note_rules.json` | Verbatim | `1867fa62eb80904c` |
| `data/maa/event_rules.json` | `git:e649527:agent/custom/climb_tower_neural/data/event_rules.json` | Verbatim | `8fa2ab42216c4ccc` |
| `data/maa/character_name_catalog.json` | `git:e649527:agent/custom/climb_tower_neural/data/character_name_catalog.json` | Verbatim | `74c7479e4a66baa5` |
| `data/maa/potential_name_catalog.json` | `git:e649527:agent/custom/climb_tower_neural/data/potential_name_catalog.json` | Verbatim | `71505999377deec1` |

### 3.4 `MaaStellaSora/MaaStellaSora` (`git:e649527`) & `dango636/StellaSora-Tower-Research` — Vendored Compatibility & Critic Modules (13 upstream files + 1 repo-authored stub)

License: `MIT` (`Copyright (c) 2024 MaaXYZ`, `Copyright (c) 2025 MaaStellaSora`; `critic/` adapted from `dango636/StellaSora-Tower-Research`, `Copyright (c) 2026 dango636`)

> Note: `stellalab/_vendor/maa_compat/climb_tower_neural/__init__.py` (71 B) is a minimal repo-authored Python package stub (not copied from upstream), bringing the directory total to 14 files (`63` upstream MIT files + `1` repo-authored stub across §3.1～§3.5).

| Local Path in This Repository | Upstream Provenance & Path | Status | Upstream SHA256 (first 16) |
| --- | --- | --- | --- |
| `stellalab/_vendor/maa_compat/climb_tower_neural/deployment_preset.py` | `git:e649527:agent/custom/climb_tower_neural/deployment_preset.py` | Verbatim | `15580f4133126059` |
| `stellalab/_vendor/maa_compat/climb_tower_neural/potential_adapter.py` | `git:e649527:agent/custom/climb_tower_neural/potential_adapter.py` | Verbatim | `d70a2542b5b8b317` |
| `stellalab/_vendor/maa_compat/climb_tower_neural/critic/__init__.py` | `git:e649527:agent/custom/climb_tower_neural/critic/__init__.py` | Verbatim | `972eddba027de61d` |
| `stellalab/_vendor/maa_compat/climb_tower_neural/critic/_projection.py` | `git:e649527:agent/custom/climb_tower_neural/critic/_projection.py` | Verbatim | `0f1815a2748d3247` |
| `stellalab/_vendor/maa_compat/climb_tower_neural/critic/_tail_projection.py` | `git:e649527:agent/custom/climb_tower_neural/critic/_tail_projection.py` | Verbatim | `5e4df2d981c0cbf5` |
| `stellalab/_vendor/maa_compat/climb_tower_neural/critic/environment.py` | `git:e649527:agent/custom/climb_tower_neural/critic/environment.py` | Verbatim | `e1509cfe9e0d7688` |
| `stellalab/_vendor/maa_compat/climb_tower_neural/critic/features.py` | `git:e649527:agent/custom/climb_tower_neural/critic/features.py` | Verbatim | `5ca43ac62d329032` |
| `stellalab/_vendor/maa_compat/climb_tower_neural/critic/network.py` | `git:e649527:agent/custom/climb_tower_neural/critic/network.py` | Verbatim | `63cafe571157d5d5` |
| `stellalab/_vendor/maa_compat/climb_tower_neural/critic/policy.py` | `git:e649527:agent/custom/climb_tower_neural/critic/policy.py` | Verbatim | `7d05b44f5a868ea2` |
| `stellalab/_vendor/maa_compat/climb_tower_neural/critic/presets.py` | `git:e649527:agent/custom/climb_tower_neural/critic/presets.py` | Verbatim | `84374e31f66e93de` |
| `stellalab/_vendor/maa_compat/climb_tower_neural/critic/rules.py` | `git:e649527:agent/custom/climb_tower_neural/critic/rules.py` | Verbatim | `ed52f400756a6c40` |
| `stellalab/_vendor/maa_compat/climb_tower_neural/critic/vendor/__init__.py` | `git:e649527:agent/custom/climb_tower_neural/critic/vendor/__init__.py` | Verbatim | `40b52ba7f291b22e` |
| `stellalab/_vendor/maa_compat/climb_tower_neural/critic/vendor/stella_sim.py` | `git:e649527:agent/custom/climb_tower_neural/critic/vendor/stella_sim.py` | Verbatim | `8a4170d26c8804c0` |

### 3.5 `MaaStellaSora/MaaStellaSora` (`git:e649527db59079ba7966c425bc27e7ea23a23cce`) — Adapted Host Overlay Modules (7 files)

License: `MIT` (`Copyright (c) 2024 MaaXYZ`, `Copyright (c) 2025 MaaStellaSora`)

> Both LF-normalized (Git blob / `eol=lf`) and Windows CRLF (`core.autocrlf=true`) full 64-character upstream stock SHA256 digests (`git:e649527db59079ba7966c425bc27e7ea23a23cce`) are listed below and verified by `scripts/install_dropin.py` and the pre-install backup/rollback scripts in [docs/MAA_DROPIN_GUIDE.md](docs/MAA_DROPIN_GUIDE.md). Adapted overlay SHA256 digests are machine-recorded per release in `release_manifest.json` (`host_overlay_activation.overlay_hashes`) and per installation in `joint_engine/.installed_overlay.json`.

| Local Path in This Repository | Upstream Provenance & Path | Status | Upstream Stock SHA256 (LF / Git Blob) | Upstream Stock SHA256 (Windows CRLF) |
| --- | --- | --- | --- | --- |
| `maa_dropin/host_overlay/value_model.py` | `git:e649527:agent/custom/climb_tower_neural/value_model.py` | Adapted (joint_engine host integration) | `f9bef356c81e7bbfeeef00b524e042fecf47c8de786ec8993f83f6a4dc60db92` | `209342b1b1c17b6983cd39d1f0ad8d29c4b040d1515a2c0448705842224140b1` |
| `maa_dropin/host_overlay/shop.py` | `git:e649527:agent/custom/climb_tower_neural/shop.py` | Adapted (joint_engine host integration) | `559bf8b94f1452371617f1df8dbb598c5407542b93e164109bdba97723e3f190` | `ffea8550d2ebe7e77ef5d6ba6728e60b3f29c5c88af730d8784409f6a713e90b` |
| `maa_dropin/host_overlay/maa_hook.py` | `git:e649527:agent/custom/climb_tower_neural/maa_hook.py` | Adapted (joint_engine host integration) | `c0eb41b476221853b0c64f26fda8f0915d9602dd371def8d2a57d89fb46c8a51` | `039d92ae67d15cb5bd26444572b220da90e04163e9991247ad5a75ae5e2a25df` |
| `maa_dropin/host_overlay/settlement_reader.py` | `git:e649527:agent/custom/climb_tower_neural/settlement_reader.py` | Adapted (joint_engine host integration) | `3f2f9cb2401fece295430d76ec440707c0bb9fa93e471efb6d1a76e69596c666` | `39977152b0b15bfdeb478e88d48a759d50bc4c9447434dd0a3c6925653d41b0d` |
| `maa_dropin/host_overlay/potential_adapter.py` | `git:e649527:agent/custom/climb_tower_neural/potential_adapter.py` | Adapted (joint_engine host integration) | `f0726284d04246b7a477b4314bbd84fe64f2e647e5f5a47ae9670d447026f7ae` | `d70a2542b5b8b317fca5da6438bec38fcd400ff03b190c09eec827894f5bce58` |
| `maa_dropin/host_overlay/observation.py` | `git:e649527:agent/custom/climb_tower_neural/observation.py` | Adapted (joint_engine host integration) | `2c345432c9c33d2469038605ee5c8a1b66542688a6a660f98b1fdae44d0b6ff5` | `eef59432b011978e6861a3af5e4ce114d0f0fb54bdc986983a85af23d6d10e2f` |
| `maa_dropin/host_overlay/decision_log.py` | `git:e649527:agent/custom/climb_tower_neural/decision_log.py` | Adapted (joint_engine host integration) | `4d01915ec1c330935d0adfc2138d6041ae0c804b2dffba077ae009b35d711f8b` | `a0012cfaa550af9c071b45ad863e697d4c8fe5e04c50defbe1a100f157d49652` |
<!-- BUNDLED_UPSTREAM_FILES_END -->

---

## 4. External Runtime & Build Dependencies (Not Vendored)

The following third-party libraries are installed separately by users or CI and are not bundled into this repository:

- **NumPy** — BSD-3-Clause License (<https://numpy.org/>)
- **pytest** — MIT License (<https://pytest.org/>)
- **PyTorch** *(optional, training & distillation only; not required for inference or MaaStellaSora drop-in)* — BSD-3-Clause License (<https://pytorch.org/>)
