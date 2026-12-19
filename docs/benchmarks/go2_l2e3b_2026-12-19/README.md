# L2-E3-B · 冻结起步价值网络的 PhysX 闭环与插值复评

基于 locomotion 5e5fa8d。Windows RTX 4070 Laptop，沿用 L2-A 受限 crawl 环境、2 节点完整 CUDA Graph、200 Hz PhysX、50 Hz MPC 和 4 Hz 高层。新建 540 个环境，10 个控制器 × 9 档目标 × 6 个并行重复，环境种子 37。每行只计首回合，读取 reset 前的末帧。未进行训练。模型哈希及逐目标结果见 [summary.json](summary.json)。

## 对照

- fixed20 固定 20 mm。rule 首帧输入 (目标 mm − 40)/4，沿用环境的就近取整，半档取偶。奇数目标相邻两档的名义终点距离均为 1 mm。
- uniform_100000、stratified_100000 分别载入 L2-D 的两份 704 次更新 SAC Actor，逐帧取 tanh 均值，自行决定起步、先行腿和残差。
- F3、F4 分别载入 L2-E3-A 三个初始化种子 37、38、39 的 3000 次更新模型。每行只用该行首帧观测，F3 在五个候选上按双网络去均值分数的平均值选最大，F4 按双网络较小值选最大。输入包含真实目标，未将奇数目标预先取整到已有目标。固定组、规则组和价值网络均在首帧指定左后腿先行，后续速度残差为零。选定的步幅锁定两个周期，MPC 持续使用物理反馈。不考察价值网络自主决定起步、切换步态或途中重规划。

## 验收

每个种子单独评估。已见目标 36、38、40、42、44 mm 的 30 行必须全部选择对应 18 至 22 mm，平均纵向误差 ≤0.5 mm。未见目标 37、39、41、43 mm 的 24 行平均纵向误差 ≤1.5 mm。另列最近两档覆盖率。九档选择须非递减，允许相邻目标同档。所有回合必须停稳、完成 8 次落足、最大分段支撑足漂移 ≤10 mm，无物理失败、超时、拒绝或回退。环境原始到位指标另按纵向 ≤4 mm、横向 ≤10 mm 统计。每个方法要求三个网络种子全部通过。每档六行同初态，不能当成六个独立训练种子。

报告程序重新加载权重，在 CPU 核对保存的 GPU 候选分数、首选和逐帧动作，检查跨步身份、锁定步幅和实际终止。逐足事件需按先行腿顺序出现，抬脚峰值 ≥10 mm，落足恢复记录连续 20 个 MPC tick 四足承重。停稳需低速、四足承重至少 50 tick 且纵向跨度 ≤1 mm。分足漂移顺序为 FL、FR、RL、RR。每组详细轨迹与逐行 JSON 仅存本机。

## 复现

在本机 isaaclab 环境和仓库根目录运行。需要 artifacts/l2e3a 的六份模型及 artifacts/l2d 的两份 100k 权重。

~~~powershell
$i = 'E:/Robot/IsaacLab/RL_Bezier_MPC'
$env:PYTHONPATH = "$PWD/src;$i/scripts;$i/source/RL_Bezier_MPC"
$env:OMP_NUM_THREADS = '1'
$out = "artifacts/l2e3b_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -u examples/eval_go2_sac.py --headless --device cuda:0 --launch artifacts/l2e3a --out $out
if (!(Test-Path "$out/episodes.pt")) { throw "missing trajectories" }
python examples/report_go2_launch.py $out
python -m pytest -s -q tests/test_go2_launch.py tests/test_go2_sac_representation.py tests/test_go2_sac_credit.py tests/test_sac.py tests/test_go2_sac_eval.py tests/test_go2_sac.py
~~~

## 实测结果

首次运行在第 80 步后中断，未产生轨迹。仅采用从头重跑的 artifacts/l2e3b_retry。除目标外初态最大差为零，CPU 复算选档与 GPU 一致。全部 540 个回合完成停稳，共 4,320 次落足恢复，无超时、物理失败、拒绝或回退。最大漂移 9.805 mm。下表误差为各子集中纵向终点绝对误差均值，单位 mm。

| 控制器 | 已见 | 插值 | 到位 | 37、39、41、43 mm 的步幅 |
|---|---:|---:|---:|---|
| 固定 | 2.419 | 1.996 | 48/54 | 20、20、20、20 |
| 规则 | 0.100 | 1.012 | 54/54 | 18、20、20、22 |
| 均匀 SAC | 2.420 | 2.000 | 48/54 | 20、20、20、20 |
| 分层 SAC | 2.425 | 2.000 | 48/54 | 20、20、20、20 |
| F3 37 | 0.100 | 1.017 | 54/54 | 18、19、21、22 |
| F3 38 | 0.106 | 1.109 | 54/54 | 19、20、21、22 |
| F3 39 | 0.104 | 1.057 | 54/54 | 19、19、21、22 |
| F4 37 | 0.106 | 1.106 | 54/54 | 19、20、21、22 |
| F4 38 | 0.099 | 1.106 | 54/54 | 19、20、21、22 |
| F4 39 | 0.104 | 1.113 | 54/54 | 19、20、21、22 |

F3、F4 均三种子通过，已见目标依次选 18、19、20、21、22 mm，奇数目标全部选相邻两档之一。F4 在奇数目标始终向上取档，实测略超出目标，插值误差高于规则。结论仅适用于固定起步条件下 36 至 44 mm 的两周期插值。尚未测试新的初始姿态、区间外指令或途中重规划。
