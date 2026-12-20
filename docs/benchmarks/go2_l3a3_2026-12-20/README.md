# L3-A3 · ContactPreviewMPC 首次拒绝

在 [A2-4](../go2_l3a2_2026-12-19/README.md) 设置下重新运行 PhysX。Windows RTX 4070 Laptop，seed 37，RL_Bezier_MPC 9332362，控制基线 e9f044c。每批三行依次为 0.50、0.75、1.00 m。记录前五个策略步或整批终止，求解拍从 0 开始，预测节点从 1 开始，每节点 20 ms。

|时域|首拒拍|首个失败节点|启动|QP 迭代|前一节点 RL 高度 mm|末节点局部 RL 高度 mm|末节点非线性 RL 高度 mm|
|---|---:|---:|---|---:|---:|---:|---:|
|5|50|5|热|9|−1.745|−5.110|−5.050|
|5|50|5|冷|9|−1.745|−5.110|−5.050|
|10|39|10|热|6|+0.056|+1.458|−3.056|
|10|39|10|冷|9|+0.056|+1.458|−3.056|

表取 1 m 行，RL 指左后足。三行结论一致。首次拒绝前所有请求均可用。两组均处于 RL 摆动的三足支撑计划，全部节点接触掩码为 1101。QP 收敛且归一化原始约束最大正违反量为 0。仅非线性滚动预测的终端足高检查失败，阈值 −2 mm。接触力、非支撑力、力矩、关节限位、流形、输入与成本均通过。高度为模型接触点相对模型地面的预测值，不能据此认定 PhysX 发生穿透。

QP 约束只含接触力与力矩。用实际候选力矩和各节点在初态处的仿射加速度映射，按半隐式积分累加切空间位移，从初态一次 integrate 后计算 FK，得到局部对照。非线性复核每拍重新计算动力学并积分。5 节点局部预测已能看见 RL 越界，非线性修正约 +0.060 mm。10 节点 RL 的偏差约 −4.514 mm。此时局部 FL 从第 7 节点起低于阈值，第 10 节点为 −9.715 mm，非线性 FL 却为 +0.997 mm。直接对所有足施加未经校准的局部高度硬约束有误拒风险。下一步先检验摆动足高度约束和候选轨迹重线性化，再回到完整闭环。

## 配对与文件

- h{时域}_t{拍}.pt 包含求解前 state、ref、acc、masks、anchors、warm，固定预算、模型约束与权重，以及原始动作、接触力、状态码、迭代数和可用标记。模型实现由仓库版本固定。10 节点在第 50 拍前整批终止。
- [诊断数据](diagnosis.json) 按快照、复放时域和启动方式索引。数组按 FL、FR、RL、RR 排列。worst_face 的 0–3 为摩擦面，4/5 为法向力下限/上限，正值表示违反。热启动使用请求进入求解器前的力矩序列，冷启动置零。完整 CUDA Graph 原时域热启动复现的状态、可用性、迭代、接触力和动作与现场逐元素一致。诊断输出仅在捕获前显式开启。
- 独立 2 节点闭环在两拍均通过。将两个首拒请求截取相同前两节点，保留相同实测状态并重新求解，冷热启动也均通过。该对照无法证明更远节点安全。诊断不修改控制器阈值，也未修复长时域。

## 复现

激活 isaaclab 环境，在仓库根目录运行。仅复放可跳过 Isaac Lab 启动，使用空目录复制本页的 pt 文件后执行诊断脚本并省略 --freeze。逐元素校验针对同机同软件栈。

~~~powershell
$i='E:/Robot/IsaacLab/RL_Bezier_MPC'
$env:PYTHONPATH="$PWD/src;$i/scripts;$i/source/RL_Bezier_MPC"
$env:OMP_NUM_THREADS='1'
$root="artifacts/a3_$(Get-Date -Format yyyyMMdd_HHmmss)"
foreach ($h in 5,10,2) {
    python -u examples/check_go2_tracking.py --headless --device cuda:0 --flow --nodes $h --freeze --out "$root/$h"
    if (!(Test-Path "$root/$h/requests.pt")) { throw "Missing capture $h" }
}
python examples/diagnose_go2_rejection.py $root --freeze
~~~
