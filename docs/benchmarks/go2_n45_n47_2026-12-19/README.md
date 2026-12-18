# Go2 N4.5–N4.7 | 支撑脚卸载与可行性恢复

本轮复用[上一轮](../go2_n42_n44_2026-12-19/README.md)的 10 节点混合动力学 OCP。每个节点 20 ms，2 次落足。Walk 和 Trot 各 27 组，覆盖 μ 为 0.2、0.4、0.6，法向力下限 0、1、5 N，机身原点集中负载 0、1.5、3 kg。固定同一逆动力学初值和一次 FDDP 结果，最多求解 8 个 QP，每个 QP 上限 32 次内点迭代。增加回溯候选会增加前向积分次数，不能据此推断墙钟时间相等。

## N4.5 逐项复现

WSL CPU 使用 Torch 2.2.2、float64。54 组原始通过判定逐项一致，代价误差均小于 1e-6。基准的 21 组 Walk 失败都接受了 8 次更新，末次 QP 均报告收敛。以下判定可以重叠。

| 检查项 | 失败组数 / 21 |
|---|---:|
| 原支撑脚冲量锥 | 21 |
| 新落地脚冲量锥 | 11 |
| 连续接触力限制 | 9 |
| 关节力矩限制 | 0 |
| 1.1 mm 逐轴落点盒 | 0 |

[逐案例诊断](walk_failures.csv)使用原始物理单位记录正残差。冲量面除以 0.02 s 后容差为 1e-7，因此原始阈值为 2e-9 N·s。另一个事件检查允许 1e-7 N·s，有 7 组失败案例的两次落足均能通过较宽松的事件检查。所有对照继续使用原来的严格阈值。最大冲量残差约 3.85e-6 N·s，最大连续力残差约 3.06e-4 N。这些是有限预算下的数值残差，不能当作无解证明或安全余量。

## N4.6 过渡约束

- 对新接触足的触地前世界速度，设置两个切向分量各自不超过 0.08 m/s，法向速度在 −0.24 到 −0.005 m/s 之间。用重置之前的状态对速度进行自动微分。
- 已知下一节点将释放的支撑脚，在最后一个支撑区间将法向力上限从 200 降至 30 N，保留原有下限。初始已离地的脚没有前序支撑节点，不能施加此限制。此项是末端卸载限制，未对整个支撑相做渐变。
- 采用未屏蔽的足端 Jacobian 约束摆动内部高度。本轮四区间摆动的三个内部节点要求至少 1、5、1 mm。原始净空检查仍独立执行。只验证采样点，未覆盖区间内碰撞。

这些是短时域实验参数，来自对基准速度、负载和净空的观察，尚未评估未见工况。

## N4.7 归一化与恢复

QP 约束行除以截断在 [0.1,100] 的行范数。线搜索按各类最大正残差衡量进展，连续力、力矩、冲量除以 dt、落点、速度和净空的尺度分别为 40 N、20 N·m、1 N、1.1 mm、0.1 m/s、5 mm。步长由 1 逐次减半至 1/32。通过与否仍在原单位下重算。可行轨迹只能由可行且代价更低的轨迹替换。

在指定恢复窗口内，未满足约束的环境以最小化力矩修正量平方替代跟踪目标，保持相同的线性化约束。重新积分并检查全部物理量。已满足限制的环境继续执行跟踪优化。adaptive 模式在出现 QP 失败后允许提前恢复。跟踪步与恢复步分开记录。tracking_small 要求当前轨迹通过全部检查、末次 QP 收敛且最后一次跟踪建议增量无穷范数不超过 0.001 N·m。该步可能在恢复之前，不能证明最终非线性最优性。

[分组数据](summary.csv)中的 original 表示按旧检查通过，feasible 要求同时满足本组新约束。所有均值覆盖该行全部 27 组，包括失败轨迹。slip 是每条轨迹所有新落脚中最大的切向速度分量绝对值，unload 是离地前最后支撑阶段的最大法向力。JSON 中 step 为末次建议步，tracking 为最近一次跟踪建议步，restored 为接受的恢复步数。

### 消融结果

| CPU 方案 | Walk 通过 /27 | Trot 通过 /27 | Walk 平均代价 |
|---|---:|---:|---:|
| baseline 原版 | 6 | 27 | 3.269 |
| motion 只加过渡限制 | 6 | 27 | 3.415 |
| scaled 只做尺度处理与延长回溯 | 5 | 27 | 3.273 |
| restore 尺度处理及最后两次恢复 | 24 | 27 | 3.295 |
| speed 在 restore 上增加速度限制 | 25 | 27 | 3.291 |
| height 在 restore 上增加净空限制 | 24 | 27 | 3.295 |
| unload 在 restore 上增加卸载限制 | 25 | 27 | 3.490 |
| joint 全部限制及最后两次恢复 | 25 | 27 | 3.450 |
| early 全部限制及最后四次恢复 | 27 | 27 | 3.497 |
| adaptive 另允许 QP 失败后提前恢复 | 27 | 27 | 3.497 |

在本组初值上，恢复阶段带来的变化最大。单独加强约束或单独改变尺度均未提高 Walk 的通过数。原始和 adaptive 的 Walk 平均代价差约 +6.96%，Trot 约 +0.33%。原始组包含不可行解，不能理解为两个可行最优解之间的代价差。

RTX 4070 Laptop 与 Windows Torch 2.7.0+cu128 复测 joint 和 adaptive。前者 Walk 为 24/27、Trot 为 27/27，三组 μ=0.2、下限 1 N 的 Walk 与 CPU 判定不同。adaptive 模式下三组仍各发生一次中间 QP 失败，之后执行恢复，最终 54 组物理判定与 CPU 一致。GPU Walk 平均代价 3.629，高于 CPU 的 3.497。硬件与 Torch 版本同时变化，未能隔离具体数值差异来源。两端 tracking_small 均为 Walk 0/27、Trot 12/27。

这些是 10 节点、两次触地、固定接触时序的确定性实验。未验证更长时域、实时延迟、闭环稳定性和硬件安全性。下一步应在滚动 MPC 中同时记录恢复前后的跟踪代价和最终点的最优性残差。

## 复现

在仓库根目录设置 PYTHONPATH 指向 src。下面的命令将 CPU 和 GPU 结果写到同一专用目录。脚本以文件名标识消融方案。

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p artifacts/n47
python -m examples.go2_recovery cpu artifacts/n47 baseline motion scaled restore speed height unload joint early adaptive
python -m examples.go2_recovery cuda artifacts/n47 joint adaptive
python -m examples.go2_recovery_summary artifacts/n47
python -m pytest -q tests/test_go2_recovery.py tests/test_go2_impact.py tests/test_go2_multistep.py tests/test_go2_native_constraints.py tests/test_qp.py tests/test_go2_constraints.py tests/test_go2_shooting.py -m "not cuda"
```

WSL 专项回归 27 项通过、4 项 CUDA 测试未选。另在 Windows 直接执行 GPU 对照。前几轮使用的 ScheduledSQP 默认求解路径保留，新策略通过 RecoverySQP 显式启用。
