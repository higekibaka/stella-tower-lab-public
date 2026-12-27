# 上游仓库贡献咨询与历史反馈草案

本文档维护面向 `MaaStellaSora/MaaStellaSora` 的最新 **`[贡献咨询]` Issue 终稿（基于 `v1.13.0` 与 `PR #159`）**，并在文末归档原针对历史基线 `dango636/StellaSora-Tower-Research`（该仓库目前返回 404，核心开发者 `dango636` 已直接在 `MaaStellaSora` 主仓维护神经网络爬塔模块）的旧草案说明。

| 序号 | 目标仓库 | 体裁 | 当前状态 | 核心内容 |
| --- | --- | --- | --- | --- |
| **终稿（当前推荐）** | `MaaStellaSora/MaaStellaSora` | GitHub Issue（`[贡献咨询]`） | **已就绪，待确认发布**（可同步附带公开研究归档仓链接） | ① 主推微 PR：结算后只读「臻藏之酿 / 万籁之音」精确修补建议（纯标准库单文件）；② 探讨 A：`ValueModel.decide()` 极窄候选重选 Hook；③ 探讨 B：5/15 修补道具下分层 T0 目标、$H=L-B-6m$ 资源守恒与 `f20_exact` 末店枚举研究交流 |
| 历史归档 | `dango636/StellaSora-Tower-Research` | 旧 Issue / Discussion 草案 | **已失效归档**（上游仓已下线/合并至 `MaaStellaSora`） | 旧 `git:e649527` `SKIP_EVENT` 差异与 `v1.10.2` 时代覆盖包 RFC 已由上游 `#130`、`#133`、`3fa4c2d` 及 `#159` 重构取代 |

---

## 终稿：`MaaStellaSora/MaaStellaSora` 三合一 `[贡献咨询]` Issue（可直接发布）

> **建议标题**：`[贡献咨询] 神经爬塔：结算后只读修补建议（臻藏之酿 / 万籁之音），兼询可选策略扩展点与终局目标研究`

````markdown
@dango636 @samipale 你们好！

感谢近期对神经网络爬塔的持续完善。我们已将本地环境更新到官方 `v1.13.0`，也仔细看了 PR #159 换用 `5.86 MB` `one.npz` 小模型以及同步潜能与音符规则的改动，整体架构精简得非常干净。

此前我们基于较早版本（`v1.10.2` / `git:e649527`）做过一些独立的爬塔策略和终局优化实验。考虑到目前主仓已经原生具备潜能＋协奏联合模型与 `NoteLedger` / `JointRoot` 运行时，我们**不再计划移植旧版的整套运行时覆盖方案**，希望改为贡献彼此独立、尽量低侵入的功能。

本 Issue 主推一项轻量结算功能，另外附上两个独立的技术探讨，均不互为前置条件，想听听维护者的意见。

---

### 一、主要贡献意向：结算后只读修补建议（纯标准库单文件，0 权重 / 0 依赖）

游戏纪录支持使用「臻藏之酿」和「万籁之音」调整已完成纪录。我们想在神经爬塔结算观察完成后，基于当局已有只读数据，计算并输出一份供玩家自行参考的最优修补方案：

- **臻藏之酿（0～5 点）**：纯整数精确 DP，严格按字典序最大化「必满 6 级达标数 → 必满实际等级之和 → 其余目标有效等级 → 最少调动点数」；仅调整已获取普通潜能（等级限制 `[1, 6]`，最低降到 1 级，跨角色互通），单独提示 `Lv.0` 未解锁且无法补出的必满目标。
- **万籁之音（0～15 枚）**：考虑多条协奏共享音符需求取最大值、总量守恒、未动维度保留原值（兼容 `>99` 溢出）且变动维度限制在 `[0, 99]`，按字典序最大化「已激活协奏数 → 额外协奏等级之和 → 最少调动枚数」。
- **安全降级**：仅输出日志建议，**不自动使用道具、不增加点击/截图/切页，不改变原有评分、购买、结算与保存流程**；观察不完整时按模块独立降级（区分 `known` / `partial` / `unknown`），绝不把未知音符库存当作 `0`，也不静默忽略未知正需求。

#### 实测参考样例（国服 2.0.0 Windows x64）

此前我们在国服 2.0.0 实机跑了 **35 局完赛结算**（含新限定角色 `小禾（圣夜）` / 杏子 / 埃莉诺 20 局 `must6=12`，35/35 局修补后实现 6 协奏全开）。以下为用 `v1.13.0` 官方目录（`disc id=214072 掌间星芒`）对拍最近一局 `小禾（圣夜）` 结算数据的实际输出：

```text
【终局修补建议（仅供参考，不自动操作）】
必满潜能: 11/12 -> 12/12 (臻藏之酿调动 1/5)
协奏全1级: 6/6 -> 6/6 (万籁之音调动 14/15)
  · 掌间星芒·摘星揽风: Lv.1 -> Lv.2
  · 掌间星芒·星落风起: Lv.1 -> Lv.2
  · 鹿鸣·流淌于梦的清风: Lv.3 -> Lv.3
  · 鹿鸣·散落的芳香: Lv.1 -> Lv.2
  · 飞吧，笼中鸟·梦想之翼: Lv.3 -> Lv.3
  · 飞吧，笼中鸟·未来之声: Lv.1 -> Lv.2
```

#### 初步实现与挂载位置

- 新增单个纯 Python 标准库文件 `agent/custom/climb_tower_neural/settlement_advisor.py`（零 NumPy、零模型权重、零第三方依赖；我们已用嵌入式 Python 3.12（`python/python.exe`）通过小规模穷举对拍、匿名供体桶核对、`>99` 边界与未知需求拦截单测）。
- 暂定在 `note_runtime.py` 的 `NoteRuntime.accept_settlement(...)` 完成 `self.finish("settlement", final=True)` 与 `self.records.emit("note_settlement_observed", ...)` **之后**执行只读调用（外部 `try/except` 兜底，不影响官方结算记录）；以 PR #159 当前快照（`d6b52cd71c4d`）为基准，不修改 `value_model.py`、`scoring.py`、`joint/` 或 `models/`。
- 正式 PR 可沿用现有五语 i18n 日志键机制（PR #159 合并后补齐五语 JSON，避免文件级冲突）。

#### 几个数据接口想请教

1. 当前是否有推荐的只读接口，从当局 `tracker` 获取普通潜能的身份、角色、品质、预设目标与实际持有等级？
2. 对 `PotentialHoldings` 中堆叠的匿名非目标潜能（`_anonymous_remainder`），是否建议配合 `projection()["H"]` 做聚合数量核对（避免仅用 `levels()` 漏掉多张可拆供体）？
3. 对使用本地潜能目录的新角色（`local_potential_catalogue=True`），是否有推荐的当局 `catalogue` 与目标身份关联接口？
4. 结算音符完整观察中，缺失的非塔属元素类型是否约定为严格 `0`，以及超过 `99` 的库存 OCR 是否能无损保留原值？
5. 协奏需求表是否建议直接复用官方 `note_rules.json` 与已确认的 `observed_concertos`？规则不完整时我们默认跳过对应求解。

如果觉得这个方向合适，我们可以先基于 PR #159 合并后的 `main` 提一个包含求解器、结算只读调用、五语日志键及穷举边界单测的小型 PR（也可以先只做潜能部分再补音符部分）。

---

### 二、独立探讨 A：新版 `ValueModel.decide()` 是否考虑极窄的可选策略扩展点？

此项与结算修补建议无依赖。我们后续若继续做自定义策略研究，希望尽量复用官方的观察、合法动作生成、联合推理和执行链，而不是再维护跨版本覆盖包。

一种极简、低维护负担的方案是：官方照常生成并评分所有合法 `ActionScore` 候选后，允许显式启用的外部函数仅返回一个**候选下标**：

```python
def choose(
    *,
    state: object,
    rows: tuple[ActionScore, ...],
    default_index: int,
    concerto_weight: float,
) -> int | None:
    ...
```

在 `ValueModel` 中仅约 15～20 行适配（使用标准库 `pkgutil.resolve_name`）：

```python
if self._selector is not None:
    spec, fn = self._selector
    evaluation.update(policy_id=spec, native_index=int(idx), policy_status="abstain")
    try:
        k = fn(state=deepcopy(state), rows=deepcopy(rows),
               default_index=int(idx), concerto_weight=float(self.concerto_weight))
        if k is not None:
            if type(k) is not int or not 0 <= k < len(rows):
                raise ValueError("invalid_selector_index")
            evaluation.update(policy_status="selected", policy_index=k)
            idx = k
    except Exception as exc:
        evaluation.update(policy_status="fallback", policy_error=type(exc).__name__)
```

- **默认状态**：不加载外部模块、不复制状态、不额外推理、零文件访问，仅保留一次空 Hook 判断。
- **兼容性**：注意到 PR #159 已移除 `decide()` 的 `preset` 参数，并将 `expected_final_levels` 改为普通潜能等级与逐协奏等级向量。只返回候选下标能让官方始终负责最终 `Decision` 与绑定 `purchases` 篮子的组装（保留原 `model_id` 不被覆盖，另在 `evaluation` 中记录 `policy_id` / `policy_status`）。
- **容错**：返回 `None`、非法下标（含布尔值或越界）或抛异常时自动回退当前官方模型（`compact.npz` / `one.npz`）的默认选择。

想请教：这种仅对官方合法候选进行可选重选的窄扩展点，是否符合项目希望维护的接口范围？若不适合纳入主仓，我们也会继续将策略实验完全留在独立研究仓内。

---

### 三、独立探讨 B：5/15 修补道具下的分层 T0 毕业目标、资源守恒与末店枚举研究

这部分属于目标函数与确定性子问题的研究交流，不涉及对 PR #159 新掉落、刷新与后验概率规则的评价（也尚未在新规则上做同条件对照评测）：

1. **可选分层终局目标**：在历史独立实验中，我们把「预设标 6 级的普通潜能全部满 6（`must6`）+ 协奏组全部至少 1 级」作为 T0 硬门槛，允许终局使用至多 `5` 点臻藏之酿与 `15` 枚万籁之音修补。
2. **目标覆盖与原始等级总和不同**：未解锁（`Lv.0`）的普通潜能无法靠调级补出；在 `5/15` 预算下，商店少买冗余音符转投关键饮品往往比单纯堆高总分更有意义。
3. **有效等级守恒判据**：对全部已解锁的 $m$ 个 `must6` 目标，令 $L$ 为普通潜能实际总等级（不含核心）、$B$ 为已获取的非 `must6` 普通潜能张数（各保留最低 `Lv.1` 不可拆），必满缺口 $\Delta=\sum(6-l_i)$、可拆供给 $S=\sum(l_j-1)$，则有恒等式 $H = S - \Delta = L - B - 6m$；潜能侧可全部修满的充要条件是「全部已解锁 $\land \Delta \le b_p \land H \ge 0$」。
4. **实机对照观察**：在 `must6=12` 的国服 20 局 `小禾（圣夜）` 实测中，6 局（`30%`）已全解锁 `12/12` 却未能满 6，且因所有非必满卡均已榨干到 `Lv.1`（臻藏实际最多只调动 `0～2` 点），均死于 $S < \Delta$ 的有效等级短缺而非修补预算不足（与我们历史冻结留出集 `must6=12` 同桶的 `31.67%` 现象一致）。
5. **末店确定性枚举（`f20_exact`）**：与 PR #159 中 `if state.shopOrdinal == 4: state = replace(state, shopReturnPhase="END")` 对应，我们曾实验在已确认末店、已知货架/余额及确定性购买组合范围内，用修补后分层目标做枚举评估，配合 F19/F20 在线滚演（`meta32` 历史规则上观察到 `26.04% -> 34.90%`）。
6. 如果 `@dango636` 后续对在 `one.npz` 奖励设计中引入「修补后 T0 达标」或末店确定性求解感兴趣，我们很乐意分享相关目标函数、守恒推导与小规模穷举对拍测试。

---

历史研究归档与复现资料（仅作算法与实验查证；`v4.0.0` 为独立研究版本号，历史集成基于 `MaaStellaSora v1.10.2`，**不适用于 `v1.13.0` / PR #159**）：

- [higekibaka/stella-tower-lab-public @ v4.0.0](https://github.com/higekibaka/stella-tower-lab-public/tree/v4.0.0)

以上三项可以完全分开讨论。我们目前最希望先推进的是**第一项只读结算修补建议**，其余两项欢迎随时交流或直接按需取舍。感谢维护！
````

---

## 历史归档说明

原针对 `dango636/StellaSora-Tower-Research`（`Cadenza-II-trainer.zip` / `git:191c9a6`）的 `SKIP_EVENT` 差异 Issue 草案、Discussion 研究笔记及针对 `MaaStellaSora v1.10.2`（`git:e649527`）的 7 文件覆盖包 RFC 均已随上游仓重组而归档；其关键方法论与实证数据已沉淀于 `docs/BENCHMARKS.md` 与本仓只读历史说明中。
