# Go2 + Z1 B9.2-A · 开发集候选库和五维教师动作

2026-12-17，本机 WSL CPU、冻结 W、Crocoddyl Box-FDDP。75 个固定支撑伸手工况，伸距 230/255/270 mm，负载 1/2.25/2.75/3.25/3.5 kg，工具 Y 偏心 0、±35、±60 mm。B9.1 独立测试清单仅在隔离测试中核对哈希和伸距，构建过程不读 B9.1 实验结果。

## 构建和选择

合并 B8.4 高度扫描及回归、B8.5 Pitch/Roll 扫描及回归。补跑固定 −120 mm、(X,Y,15,−3,2s) 和 (X+10,round(Y/2),30,−6,2s)，X/Y 是开发集原参考，s 为偏心符号。已有相同固定参考的 5 组不重复跑。核对模型、先验、原任务目标、求解协议和重复结果，按工况及五维指令去重。候选数量因历史扫描而不均衡。

每个任务只选一个已执行的完整动作，禁止逐维拼接或平均。沿用 B8.4 完成条件，未通过或存在负摩擦裕度、负 J3 余量时不选。成功候选分两级，优先各足全程最低摩擦裕度 ≥3 N 且 J3 余量 ≥3 Nm 的严格级。3 Nm 为本次选择的 30 Nm 模型限额的 10% 缓冲。其余成功候选仅供复核。没有可用动作时不生成标签。

同级按下列分数降序，精确同分按动作向量字典序。权重和阈值在补跑前设定，是设计选择，未在独立测试集上优化。

- 35% 末端精度，1 / (1 + 0.5 × (峰值 / 1 mm + RMSE / 0.5 mm))。
- 15% J3 余量，(30 Nm − 全程绝对峰值) / 10 Nm，截断至 [0,1]。
- 30% 支撑，75% 来自最弱足裕度除以 6 N 并截断至 [0,1]，25% 来自 1 / (1 + |RL − RR| / 3 N)。各足取全程最低 0.6 Fz − |Fx| − |Fy|。
- 20% 求解，60% 计划接受率和 40% 求解收敛率。每回合 16 次请求。墙钟耗时不参与排序。

## 克隆接口

[bc.npz](bc.npz) 仅含严格标签，按任务而非仿真步采样。x 列为伸距 mm、质量 kg、偏心 mm。action 列为 X/Y/Z mm、Pitch/Roll 度，都是叠加在原始参考上的 Bézier 峰值，非实测位姿。x_norm 使用 train 子集的均值及标准差。target 为 action 逐列除以 [120,20,30,6,4]，部署时乘回 scale。train、val 为互斥布尔掩码。验证组为 (230,3.25)、(255,2.75)、(270,2.25)，同组所有镜像与居中样本一起划分。该划分用于检查克隆拟合，底层开发规则已见过开发集。

## 结果

644 条历史记录和 220 条新仿真，扣除 151 条重复后为 713 个工况与动作组合。373 个严格合格、50 个仅供复核、290 个未通过。每工况只取一个动作，70 个任务有可用完成轨迹，60 个达到严格门槛。10 个仅供复核的任务全部低于 3 N，集中在 255 mm 配 3.5 kg、270 mm 配 3.25 kg。另 5 个 270 mm 配 3.5 kg 的任务无完成轨迹。库内事后选择依赖实际执行结果，不能作为在线策略成功率。

![按工况的标签覆盖](coverage.png)

在 B8.5 组合策略已有的 69 个成功工况上，比较相同任务集合，包含仅供复核标签。

|来源|TCP 峰值均值 mm|RMSE 均值 mm|平均 J3 余量 Nm|平均最弱足 N|接受 / 收敛 / 请求|
|---|---:|---:|---:|---:|---:|
|B8.5 组合|1.103|0.530|9.751|5.261|1104 / 1102 / 1104|
|教师|1.080|0.515|9.760|5.276|1104 / 1102 / 1104|

额外完成 270 mm、3.25 kg、+35 mm 工况来自历史 Roll +2° 扫描，最弱足 1.582 N，未纳入默认克隆。严格标签覆盖没有超过 B8.5 的 60 组。严格集平均 TCP 峰值 1.051 mm、RMSE 0.497 mm、J3 余量 10.432 Nm、最弱足裕度 5.799 N。960 个请求均接受并收敛。

训练 45 条，验证 15 条。训练集中高度 +30 mm 有 40 条，Pitch −6° 有 39 条，Roll 0° 有 29 条。验证集中不含 ±4° Roll 标签。建议 B9.2-B 增加按伸距和质量分组交叉验证，比较常量动作与逐维误差，并对预测动作单独做闭环复验。

[候选及分项得分](candidates.csv) · [全部成功标签](teachers.csv) · [严格标签](strict.csv) · [未解决](unresolved.csv) · [统计](summary.json) · [实验清单](plan.json)

## 复现

保留 B8.4、B8.5 原归档与冻结代码。在仓库根目录从已存轨迹复核，测试中只读 B9.1 冻结清单。

~~~bash
R=docs/benchmarks/go2_z1_b92a_2026-12-17
python examples/go2_z1_b92a_teacher.py "$R" artifacts/b92audit
python examples/go2_z1_b92a_plot.py artifacts/b92audit
python -m pytest -q tests/test_phase_b92a.py
~~~

在 B8.5 的 Linux 冻结环境中补跑到新目录

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python examples/go2_z1_b92a.py artifacts/b92fresh
python examples/go2_z1_b92a_teacher.py artifacts/b92fresh artifacts/b92freshreport
~~~

Torch 读取

~~~python
import numpy as np
import torch
with np.load("docs/benchmarks/go2_z1_b92a_2026-12-17/bc.npz", allow_pickle=False) as data:
    train_x, train_y = [torch.from_numpy(data[k][data["train"]]) for k in ("x_norm","target")]
    val_x, val_y = [torch.from_numpy(data[k][data["val"]]) for k in ("x_norm","target")]
~~~
