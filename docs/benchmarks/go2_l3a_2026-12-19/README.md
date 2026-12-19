# L3-A · Go2 米级直行

L2 在 9a25bac 收尾。[周期级实验](../go2_l2f3_2026-12-19/README.md) 与默认 18–22 mm 模式保留为回归与价值学习对照。L2 的排序回归改善了受控末周期的估值，尚未得到完整在线行走策略。L3 不加载其权重。

## 任务与范围

沿用 [AugMPC 第 V 节](https://arxiv.org/pdf/2603.10878) 的位置误差生成速度指令思路。提供二维圆盘均匀采样、世界系速度斜坡和范数限幅。直行环境采用固定正 x 目标，4 Hz 观测附加平面速度指令。奖励包含平面速度误差指数、实际步幅变化和按 15 kg 标称质量估算的正净关节功率成本（步末采样）。仅验证有限值。固定 crawl 规则接管步幅，外部动作只用于起步与初始镜像，实际步幅另记。尚未训练 SAC，未验收转向、自由接触或无限时域目标更新。

快速模板将移重、摆动、落足节点从 50/50/20 改为 30/25/14，支撑偏移比例从 0.75 调至 0.52。首个落足节点等待接触与连续 20 拍承重恢复，后续保留 13 拍供 4 Hz 请求到达。试用单节点落足时下一请求来不及发出，八行均在第一次落足后失败。改为 14 后 24 至 80 mm 间隔 8 mm 的八行全部完成三个周期。摆腿实测前移检查改为与指令相差不超过 10 mm。保留抬脚至少 10 mm、支撑段漂移不超过 10 mm。

周期边界读取实测位置。限速 0.08/8.2 m/s，速度增益 0.55/8.2 每秒。40 mm 起步，每周期最多增大 20 mm，限幅 20–80 mm。剩余距离不超过 50 mm 时按余量收步。实际周期含等待约 8.2 s。停稳要求四足承重，连续至少 50 拍线速度、角速度及关节速度分别不超过 0.01 m/s、0.04 rad/s、0.1 rad/s，末 50 拍纵向跨度不超过 1 mm。

## 结果

Windows RTX 4070 Laptop，seed 37，一批三个环境，每距离一次。200 Hz PhysX，50 Hz 双节点完整 MPC CUDA Graph 共 5838 批，运动生成与仿真在图外。仅统计各自第一次自动 reset 前的完整回合。三行均无中途 reset、拒绝或回退，132 次落足，边界锚点跳变为零。验收要求平面终点误差不超过 4 mm、末航向误差不超过 2°、起步两周期均速递增至巡航、末两周期均速递减、巡航均速与限速相差不超过 10%。末周期含停稳。详见[逐周期记录](summary.json)。

|目标 m|周期|耗时 s|平面终点误差 mm|最大超调 mm|巡航 m/s|4 Hz 纵向速度 MAE m/s|
|---|---:|---:|---:|---:|---:|---:|
|0.50|8|67.50|0.140|23.04|0.009763|0.03325|
|0.75|11|92.00|0.126|21.21|0.009760|0.03339|
|1.00|14|116.75|0.114|19.37|0.009759|0.03341|

周期级进度达标。4 Hz 速度误差大于限速，46–47% 的采样间隔出现机身纵向回摆，横向峰值约 27.76 mm。平滑速度跟踪仍未解决。物理运行后将轨迹缓存改为显式启用，补充实际步幅字段及 L2 采集器误接保护，控制参数不变。

![位移和速度](tracking.png)

## 在 isaaclab 环境复现

~~~powershell
$i='E:/Robot/IsaacLab/RL_Bezier_MPC'
$env:PYTHONPATH="$PWD/src;$i/scripts;$i/source/RL_Bezier_MPC"
$env:OMP_NUM_THREADS='1'
$out="artifacts/l3a_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -u examples/check_go2_tracking.py --headless --device cuda:0 --out $out
python examples/report_go2_tracking.py $out --plot
if ($LASTEXITCODE) { throw "L3-A failed" }
python -m pytest -s -q tests/test_goal_tracking.py tests/test_crawl_tensor.py tests/test_cycle_sac.py tests/test_go2_sac.py tests/test_go2_l15d.py tests/test_sac.py
~~~

绘图选项依赖 Matplotlib，原始 straight.pt 保留在本机。
