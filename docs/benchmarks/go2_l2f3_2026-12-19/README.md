# L2-F3-A/B 周期级连续动作与末周期价值诊断

Windows RTX 4070 Laptop，Isaac Lab PhysX 种子 37，256 行，200 Hz 物理、50 Hz 双节点完整 ContactPreviewMPC CUDA Graph、4 Hz 外层。每批独立启动，检查图对象复用。运动生成、周期采集、策略计算与物理在图外。异步压缩使用 nonzero，有主机同步，本次不测吞吐。

## A · 转移定义与验收

在 continuous=True、cycles=3 的 Go2SACEnv 上挂接 CycleCollector。外层动作控制起步与镜像，策略只在第一个运动节点和实际周期切换节点被调用。回调接收本次决策行的四维状态及行号，返回归一化步幅 [B,1]，物理步幅 20+2a mm。状态为局部 x（m）、目标（mm）、剩余周期和归一化剩余平均步幅。诊断使用固定目标、固定腿序和水平地面。训练新任务需显式设置每行目标，默认采样仍沿用旧任务。CycleReplay 使用 sample() 和按周期折扣的 SAC(obs=4,actions=1)。周期内不折扣。一次标准 SAC 抽样更新只检查数值有限。

每个决策附环境、回合、周期编号和物理起止 tick。起步前等待不计入回报。每个 4 Hz 步的奖励为到目标绝对误差减少量（m）乘 100，扣 0.005，成功加 2，失败扣 3。跨周期的步按边界位置和物理时间比例拆分进度及时间项，终局奖励只给最后一段。手动 reset 丢弃未完成片段。自然终止和时间截断保留 reset 前末态，只有自然终止关闭 bootstrap。中途截断的剩余周期包含未完成的一步，这一约定用单测检查。物理实验未触发超时。

每批 255 行为 5 个目标 × 17 个候选 × 3 组错峰，另 1 行在摆动中 reset 后重新起步，复核其余 255 行不变。每行连续三个周期，前两周期固定 20 mm，末周期改变。逐拍对照生效步幅，保存实际经验池和外层原始日志。离线核对身份、时间、前后状态、动作、四次落足归属、承重恢复、停稳、漂移和终止。分别由跨步日志及端点误差重算奖励，容差 1e-5。拒绝、回退或漏行均中止。仿真之后补充了 reset 时清空非活跃缓存和截断剩余周期逻辑，另有单测覆盖。

## B · 方法

[粗网格报告](report.json) 使用 58 至 62 mm 目标和 18 至 22 mm 候选（0.25 mm 间隔）。前两组 170 条末周期记录训练，第三组 85 条留出。中断行只做隔离检查。每个目标统一取留出组 20 mm 动作前的观测评分。前两周期动作相同。种子 37、38、39 为网络初始化重复。CPU 单线程，双 Q 各两层 256 ReLU，Adam 0.0003，全批量 1500 次，取双 Q 较小值。末步无 bootstrap，监督信号直接使用真实末周期累计奖励。仅诊断末周期价值，未验证早期周期的长期信用分配或在线 actor 收敛。

- direct 输入归一化步幅。
- relative 输入动作减去状态中的归一化剩余平均步幅。
- ranking 在 relative 均方损失上增加 0.1 倍同目标成对分差交叉熵，温度 0.01。此项在观察前两组后增加，属于探索性比较。

[细网格报告](fine.json) 使用新一批仿真。每个目标执行 8 个局部探针（0.05 mm 间隔，裁剪至物理范围）和 9 个双 Q 在 401 点扫描选出的动作，每个动作 3 次。按探针平均回报最大值作为局部对照，不保证全局连续最优。真实执行的是冻结选定的步幅。未重新训练网络，也没有引入未见目标。

## 复现

在 isaaclab 环境仓库根目录执行，原始 PT 留在本机。

~~~powershell
$i='E:/Robot/IsaacLab/RL_Bezier_MPC'
$env:PYTHONPATH="$PWD/src;$i/scripts;$i/source/RL_Bezier_MPC"
$env:OMP_NUM_THREADS='1'
$out="artifacts/l2f3_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -u examples/check_go2_cycle_sac.py --headless --device cuda:0 --out $out
python examples/report_go2_cycle_sac.py $out
if ($LASTEXITCODE) { throw "cycle audit failed" }
python -u examples/check_go2_cycle_sac.py --headless --device cuda:0 --out $out --refine
python examples/report_go2_cycle_sac.py $out --refine
if ($LASTEXITCODE) { throw "fine audit failed" }
~~~

## 实测结果

两批各 768 条有效周期，2263 次批量求解，3072 次落足，最少停稳 53 拍。两批最大回报差均为 5.73e-6 以内。最大单段漂移分别为 9.723、9.732 mm。粗网格 253/256 到位，其余三次均为目标 58 mm 配累计指令 62 mm，实测 62.131 至 62.139 mm，超出 4 mm 成功半径。全部停稳，无拒绝或回退。细网格 256/256 到位停稳。

|方法|粗网格命中（各种子 /5）|58、62 mm 粗网格最优动作 Q 绝对误差均值|预测平均跨度 mm|重放终点 MAE mm|
|---|---|---|---:|---:|
|direct|1、4、2|0.00522、0.01874|3.953|0.1102|
|relative|2、4、2|0.01066、0.01495|3.903|0.1151|
|ranking|4、4、3|0.00138、0.00862|3.813|0.0467|

粗网格最佳末步为 18、19、20、21、22 mm。细探针最佳为 18、18.90、19.90、20.90、21.85 mm，跨度 3.85 mm。ranking 相对细探针的平均有符号步幅偏差依次为 0、+0.023、−0.007、−0.037、−0.037 mm。高端部分内移符合实测前冲补偿，仍有种子间差异。三种方法都未在三个种子稳定命中全部粗网格最优动作。排名改善仅限本次受控末步任务。

原始工件 SHA-256
- cycles.pt 8F45DA483304356FE93D241B5B93E208C6266A76070062C7D63076C7BB463D9B
- fine.pt 9274988D87A16CFD6DAFA98E076AF3D0E7EBBF7F11B382FC166F01928E5877B3
