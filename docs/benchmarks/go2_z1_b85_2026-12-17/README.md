# Go2 + Z1 Phase B8.5 · 姿态参考与回退时序

本机 2026-12-17，冻结 W、Crocoddyl Box-FDDP、已知刚性载荷、固定四足支撑。保留 [B8.4](../go2_z1_b84_2026-12-17/README.md) 的 XY、+30 mm 高度参考、原始末端任务、先验、移位热启动、每请求 5 次迭代上限和 250 ms 虚拟延迟。完成要求原约束通过、满 10.5 s、原任务 TCP 峰值及保持误差均不超过 5 mm。3 N 是额外裕度目标。

## 先诊断 15 个失败工况

逐次记录接收端 delivery、控制实际应用时的 return_to_standing 和积分步末的接触力。越界按 0.6 Fz − |Fx| − |Fy|、Fz − 2 或 200 − Fz 低于 −1e−5 N 判定。回站模式也用于正常收尾，8 s 前首次进入才记为提前回站。

15/15 首次拒绝均早于首次回站 450 ms，首次力越界再晚 25–45 ms。首次拒绝所对应的求解诊断中，11 组为动力学缺口，4 组同时有摩擦问题。首次越界为止 J3 峰值不超过 25.65 Nm（模型限额 30 Nm），接近 29 Nm 的峰值发生得更晚。计划预测约束与仿真实际受力分开记录。未干预回退控制，事件顺序不能证明因果。

## 姿态命令和选档

姿态参考为原基座旋转右乘 Ry(Pitch) Rx(Roll)，角度乘 B8.4 的 Bézier 包络。保留基座位置、质心位置、末端目标和支撑约束。角度为相对命令，实际姿态按 4–5 s 世界系 ZYX 欧拉角平均。其余模型与求解参数不变。

在 15 个失败工况扫描 Pitch ±2°、±4°、±6°，再固定 −6° 扫描 Roll ±2°、±4°。依次优先完成数、接受数、更低的平均 J3 峰值和更小角度。Pitch −6° 恢复 4 组，−4° 恢复 1 组。Roll 对 12 个侧偏工况按偏心符号镜像评分，同向 4°、2° 分别完成 7、6 组，反向均为零。居中在回归时取 0°。评分见 summary.json 的 scores，后两项取负值以便最大化。

诊断 15 次、Pitch 90 次、Roll 60 次、全量回归 225 次，共 390 次闭环。原失败组用于选择动作，回归复用了这些工况，数据仅说明开发集表现。

## 回归结果

|策略|完成|完成且 ≥3 N|提前回站|接触越界|接受 /1200|收敛 /1200|总迭代|最小 J3 余量 Nm|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|XYZ|60|55|15|15|1105|1102|4307|0.900|
|Pitch −6°|64|58|11|11|1150|1139|4274|1.117|
|Pitch −6° 和镜像 Roll 4°|69|60|6|6|1172|1163|4273|1.047|

两种干预均保留全部 60 个原成功工况。组合恢复 255 mm / 3.5 kg 的全部 5 组，以及 270 mm / 3.25 kg 除 +35 mm 外的 4 组。全部新增成功均未达到 3 N。剩余 6 组还包括 270 mm / 3.5 kg 的全部 5 组。未测试连续角度最优性，未覆盖实机及未知载荷。

以下为共同成功 60 组的均值。J3 余量为 30 Nm 减去全回合绝对峰值，含回退阶段。摩擦裕度为每足全程最低值，最弱足先按回合取四足最小再平均。

|策略|TCP 峰值 mm|RMSE mm|FL N|FR N|RL N|RR N|最弱足 N|J3 余量 Nm|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|XYZ|0.964|0.443|42.86|42.84|4.77|4.76|4.672|10.441|
|Pitch|1.074|0.506|42.98|42.96|6.28|6.27|5.974|10.455|
|组合|1.078|0.515|42.91|42.90|6.18|6.16|5.797|10.423|

组合在 60 组中的最弱足裕度全部提高，最低 3.287 N，TCP 峰值也全部上升。J3 余量 17 组提高、43 组降低。后足绝对裕度差均值由 0.19 增至 0.75 N。保持段平均实测 Pitch 从 7.40° 降到 1.85°，按偏心方向对齐后实测 Roll 均值约 3.87°。仅 Pitch 的平均最弱足裕度和全组最差 J3 余量更大。建议后续独立网格对照按需开启 Roll，并把回退过程单独列作评价指标。

![时序与回归](comparison.png)

[首次事件和 J3](diagnosis/episodes.csv) · [Pitch](pitch/episodes.csv) · [Roll](roll/episodes.csv) · [全量回归](regression/episodes.csv) · [回归逐请求](regression/requests.csv) · [汇总](summary.json) · [矢量图](comparison.pdf)

## 复核

从仓库根目录执行，需保留 B8.4 归档和四阶段压缩记录。相同输入比对不包含墙钟耗时。

~~~bash
R=docs/benchmarks/go2_z1_b85_2026-12-17
python examples/go2_z1_b85_analysis.py "$R" artifacts/b85audit
python examples/go2_z1_b85_plot.py artifacts/b85audit
python -m pytest -q tests/test_phase_b85.py tests/test_phase_b84.py tests/test_phase_b83.py tests/test_phase_b82.py tests/test_phase_b81.py
~~~

在 B8.4 冻结环境重跑到新目录，回归锁定本次选档。分析会重新核对选档和旧基线。

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D=artifacts/b85fresh
python examples/go2_z1_b85.py "$D/b85diagnosis" diagnosis
python examples/go2_z1_b85_timing.py "$D/b85diagnosis"
python examples/go2_z1_b85.py "$D/b85pitch" pitch
python examples/go2_z1_b85_select.py "$D/b85pitch" pitch
python examples/go2_z1_b85.py "$D/b85roll" roll -6
python examples/go2_z1_b85_select.py "$D/b85roll" roll
python examples/go2_z1_b85.py "$D/b85regression" regression -6 4
python examples/go2_z1_b85_analysis.py "$D" "$D/report"
~~~
