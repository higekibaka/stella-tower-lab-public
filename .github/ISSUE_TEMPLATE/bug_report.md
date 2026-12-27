---
name: Bug report
about: 反馈模型推理、C++17 原生加速、在线搜索或 MaaStellaSora 适配问题 / Report a bug
title: "[Bug]: "
labels: bug
assignees: ""
---

## 问题描述 / Summary

<!-- 请简述遇到的问题（如报错信息、异常决策、DLL 加载失败或测试不通过） -->

## 运行环境 / Environment

- **操作系统 / OS**: (e.g. Windows 11 x64 / Ubuntu 24.04)
- **CPU 型号与指令集 / CPU**: (是否支持 AVX2/FMA，若不确定可留空)
- **Python 版本**: (e.g. 3.12 嵌入式 / 系统 Python 3.12)
- **使用方式**: [ ] 独立仓库推理/测试  [ ] MaaStellaSora 热插拔 (`joint_engine`)
- **游戏区服与版本** (实机适配时填写): (e.g. 国服 2.0.0；注意当前日服尚未完成实机事件对齐验证)

## 模型与搜索配置 / Profile & Backend

- **模型档位 / Profile**: (e.g. `universal` / `light_dust_special` / `light_dust_afk` / `cadenza_v2`)
- **原生引擎 / Native DLL**: [ ] 使用 `stella_sim_native.dll`  [ ] 纯 NumPy 回退 (`STELLA_ONLINE_SEARCH=0` 或无 DLL)
- **道具预算 / Modifiers**: (e.g. `5/15`, `0/0`)
- **权重与 DLL 校验**: [ ] 已核对 `SHA256SUMS.txt` 一致

## 复现步骤 / Steps to Reproduce

1. ...
2. ...

## 期望行为与实际结果 / Expected vs Actual

- **期望 / Expected**:
- **实际 / Actual**:

## 日志与补充信息 / Logs

<!-- 粘贴前请务必脱敏，移除本机用户名路径或账号相关信息 -->

```text
```
