# L1.5-C3 · Go2 完整 ContactPreviewMPC 图重放

128 环境、5 节点热身后平均 72.76 ms，八次最大 75.93 ms。达到本轮 150 ms 均值目标，仍高于 50 Hz 的 20 ms 周期。基于 [C2](../go2_l15c_2026-12-19/README.md) 的 QP 图路径在同一进程配对比较。默认控制器保持原有实现，未接入 PhysX 闭环。

## C3-A · KKT 捕获

本机 Windows、RTX 4070 Laptop、Torch 2.7.0+cu128。用 30×30 FP64 单位矩阵复现捕获限制，逐项比较捕获前和重放后的数值。表中记录已测形状，未推断通用批量上限。

| 算子 | 通过的 (批量, 右端项数) | 捕获失败 |
|---|---|---|
| solve_ex | (8,1)、(8,13)、(16,1)、(16,13) | (29,1)、(30,1)、(32,1)、(40,13) |
| lu_factor_ex | (8,1) | (40,13) |
| lu_solve | (8,1)、(40,13)、(128,1) | 未观察到 |

LU 分解本身即可触发捕获错误。仅将独立 KKT 系统每 16 行一组调用原 solve_ex，拼回解和 info。物理计算仍按原批量执行。外层分批或直接把 TorchScript 换成普通算子都会引入末位差异，曾观察到首动作最大差异约 6.04e-7。最终使用注册的 CUDA 算子封装分组，保持原 TorchScript 计算顺序，避免编译时展开全部分组。

## C3-B · 合并检查与完整捕获

状态推进按时间顺序执行。收集各节点状态、足位置与力后，在 B×T 上并行检查接触力、足高、关节、流形、力矩和摆动足零力，按环境要求全部节点通过。原成本和可行性判据不变。完整图还包括动力学映射、QP 构造、16 次内点迭代、非线性推进、状态码、热启动更新及动作选择。

| B | T | C2 ms | 仅合并检查 ms | 完整图 ms | 完整图最大 ms | 相对 C2 倍速 | 可用行/s | 完整图首次调用 s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 5 | 227.89 | 204.46 | 21.69 | 22.40 | 10.50 | 368.76 | 14.39 |
| 8 | 10 | 389.86 | 340.43 | 43.13 | 44.38 | 9.04 | 185.49 | 14.73 |
| 32 | 5 | 239.70 | 213.32 | 29.99 | 31.22 | 7.99 | 1066.85 | 14.44 |
| 32 | 10 | 443.10 | 394.43 | 95.70 | 96.43 | 4.63 | 334.36 | 14.88 |
| 128 | 5 | 262.70 | 240.63 | 72.76 | 75.93 | 3.61 | 1759.11 | 14.38 |
| 128 | 10 | 631.44 | 587.19 | 308.01 | 322.07 | 2.05 | 415.57 | 15.55 |

[原始数据](results.json)来自 [L1.3 冻结 PhysX 快照](../go2_l13_2026-12-18/eight.pt)，与 A/B 同一输入哈希。每种配置 8 个 tick，各 8 行，按需复制到 32、128 行。首次调用含编译、捕获和一次求解，另预热两次。稳态每个 tick 三路轮换顺序，分别清空热启动并同步，记录 compute 的同步墙钟耗时，含图输入复制与结果克隆。测量不包含仿真、重置、参考生成和结果比对。48 组三路动作、状态码、状态与控制轨迹、代价、迭代数、可用性、接触力和热启动均通过零容差对照，全部行可用。

零容差结论限于相同形状预热后的对照。额外诊断中，普通 TorchScript 路径首次以 B×T 调用时与两个图版本的最大首动作差为 5.31e-7。两个图版本彼此一致。连续热启动测试先为普通路径补做两次同形状预热并重置，避免将首次编译差异混入稳态比较。

单独合并检查在 128 行、5 节点节省约 22 ms。其余收益来自完整捕获和 KKT 实现变化的组合。128 行、10 节点的长时域开销仍突出。系统未独占，只有 8 次测量，吞吐为求解行数，不代表独立训练样本。后续应扩大时域和批量回归，验证困难拒绝行和 PhysX 独立 reset。

## 使用与复测

每个固定批量、时域、配置和 CUDA 流使用独立实例。创建后保持 tracker 参数不变。首次传入有效输入预热，调用 reset 后再开始采样。返回结果独立持有，warm 和 forces 是会更新的缓冲区。

```python
from crocoddyl_batched_mpc.contact_graph import ContactPreviewGraph

solver = ContactPreviewGraph(tracker, horizon=5)
solver.compute(state, ref, acc, masks, anchors)
solver.reset()
action, result = solver.compute(state, ref, acc, masks, anchors)
```

```powershell
$env:PYTHONPATH = "$PWD/src"
$env:OMP_NUM_THREADS = "1"
python examples/benchmark_contact_graph.py --output artifacts/c3/results.json
python -m pytest -q tests/test_preview_graph.py tests/test_contact_preview.py
python examples/probe_preview_kkt.py '8,1,solve' '16,13,solve' '40,13,backsolve'
```

如需复现失败，单独执行 `python examples/probe_preview_kkt.py '40,13,factor'`。本机预期退出码为 1，失败后需在新进程中继续探测。
