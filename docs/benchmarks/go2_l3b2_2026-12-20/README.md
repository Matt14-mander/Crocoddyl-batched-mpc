# Go2 L3-B2 自由选足与 A4-2 闭环回归

## B2-A 动作与接触

`make_free_env` 复用 B1 的二维目标、速度指令、奖励与终止前观测。67 维观测依次包含 37 维状态、忙碌标志、进度、落足等待、恢复进度、选足编号、初始稳定进度、拒绝状态、上次十维动作、当前四足掩码、四足载荷、停止标志和四维任务指令。停止标志在本轮探索中保留为假，失败终止、时限截断。本轮不评测到达目标。

每 250 ms 采样一次十维动作，前六维给预测参考叠加机身线速度与角速度残差，满幅分别为 (3,3,1) mm/s 与 (6,6,8) mrad/s。后四维按 FL、FR、RL、RR 排列，负值请求摆动，冲突时取最负者，同值取编号小者。足序和发起时机自由，当前只允许单足离地。初始稳定 20 个 50 Hz 周期，忙碌时丢弃新请求，不排队。25 拍移重、25 拍原地摆动、落足等待与恢复、25 拍回中。落足高度相对起摆在 5 mm 内且连续 3 拍四足承重才更新该足水平锚点，确认拍计入连续 20 拍承重恢复。摆动期三足承重时抬高至少 10 mm，落足等待上限 180 拍，支撑段三维漂移上限 10 mm。每拍生成接触掩码和参考，切换时清对应行热启动。2 节点原始 MPC 保持完整 CUDA Graph，调度、物理仿真与经验写入在图外。

位置参考仍来自站姿移重库，落脚点没有按速度向前或侧向推进。该实验只验证受保护的随机探索和实际抬落脚。尚未开放同时多足摆动、长距离追踪或 SAC 参数更新。

## B2-B 归因与独立重置

每批种子 37，每行 8 s、32 次决策、400 次 MPC。第 2 步给第 0 行 FL 强制请求，第 5 步在该行摆动期间单独重置。检查其他行调度缓冲、目标、上次动作、接触掩码和热启动逐元素不变。重置行清空热启动与旧动作，首步不执行旧摆动。一个请求跨多个决策，调度器按行、回合、决策记录原发起者，分别核对开摆、三足支撑实测抬高和恢复事件。4 Hz 即时奖励属于当前决策，不将延迟事件奖励重复计入旧样本。标准 SAC Replay 保存原动作与身份等七个字段，逐条回读并校验相邻观测、速度、分项奖励与终止标志。执行指令和事件归因在验收轨迹中另行核对。尚未使用原三维动作的分层采样器。

## B2-C 本机结果

|环境|转移|请求|获准|开摆|恢复|未完|漂移 mm|转移/s|MPC 行/s|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|1|32|74|4|4|2|1|5.115|1.33|16.6|
|8|256|495|32|29|23|8|5.116|16.03|200.4|
|32|1024|2005|128|119|95|32|5.119|23.58|294.7|
|128|4096|8116|512|476|383|128|5.142|82.48|1030.9|
|256|8192|16320|1024|957|767|256|5.153|159.18|1989.7|
|512|16384|32695|2047|1916|1535|511|5.159|330.13|4126.6|

每档扣除 6 步启动与重置，按后 26 步的同步墙钟计时，包括仿真、控制、写池和进度输出。MPC 行数按每批并行行数折算。单种子单次测量，非实时保证。JSON 的 peak_mib 仅为 PyTorch 分配峰值，未含整个 Isaac 进程。swing 统计掩码切换，tripod_ticks 统计实测合格拍数。每档主动中断 1 次，窗口末尚未恢复数为获准减恢复再减 1，未对这些动作的最终结果作推断。

## A4-2 直行

[完整任务结果](a42.json) 为 0/3。0.5、0.75、1 m 在首个左后足摆动进入预测时域时都出现状态码 3，0.75 s 决策边界终止，未完成首次落足。分别回退 4、1、1 拍。批量 3、5 节点，扣除前 10 拍后仅余 28 拍，求解中位数 14.56 ms。不能从这段短测推断全程性能。

第二次运行保存了[完整前缀](requests.pt)。第 31 拍（从 0 编号）重放的状态码、可用标志、迭代数、接触力和首步动作均与冻结值逐元素一致。[诊断](rejections.json)显示前四节点全支撑，第五节点左后足离地，线性不等式正违反量均为零，非线性复核无违规。三行首次 Cholesky 失败在第 10、14、10 次迭代（从 1 编号），当时仍在迭代，info=60。QP 因分解失败锁存无效，未证明原问题不可行。保持原阈值，未跳过分解检查。建议下一步在同快照检查矩阵条件数、缩放和有界正则化，再重跑全程。A4 的旧快照恢复率不能替代闭环验收。

## 复现

在 isaaclab 环境的仓库根目录运行。完整直行报告若不通过会返回 1。诊断单独冻结相同配置的闭环前缀。

~~~powershell
$i='E:/Robot/IsaacLab/RL_Bezier_MPC'
$env:PYTHONPATH="$PWD/src;$i/scripts;$i/source/RL_Bezier_MPC"
$env:OMP_NUM_THREADS='1'
$out="artifacts/b2_$(Get-Date -Format yyyyMMdd_HHmmss)"
New-Item -ItemType Directory -Path $out
foreach ($n in 1,8,32,128,256,512) {
    python -u examples/check_go2_free.py --headless --device cuda:0 --count $n --out "$out/free$n.json"
}
python examples/report_go2_free.py $out
python -u examples/check_go2_tracking.py --headless --device cuda:0 --flow --nodes 5 --correction 2 --out "$out/straight"
python examples/report_go2_tracking.py "$out/straight"
python -u examples/check_go2_tracking.py --headless --device cuda:0 --flow --nodes 5 --correction 2 --freeze --out "$out/freeze"
python examples/report_go2_corrected.py "$out/freeze"
python -m pytest -s -q tests/test_free_contact.py tests/test_go2_a4_b1.py tests/test_go2_rejection.py tests/test_contact_preview.py tests/test_goal_tracking.py tests/test_preview_graph.py tests/test_go2_sac.py tests/test_qp.py
~~~
