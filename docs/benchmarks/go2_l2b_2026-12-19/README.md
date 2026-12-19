# L2-B · Go2 在线 SAC 更新验收

基于 locomotion 8b75728 与 RL_Bezier_MPC 9332362。沿用 [L2-A](../go2_l2a_2026-12-19/README.md) 的 128 个环境、两节点完整 CUDA Graph、56 维观测和三维受限动作。使用普通环境重新采集，无注入故障，无强制截断。Windows RTX 4070 Laptop，Isaac Sim 4.5。

## 训练与验收范围

- 128 个高层步，每步每行 0.25 s。前 79 步均匀随机收集 10,112 条，首次越过 10,000 后立即更新。之后每步用当前策略随机采样并做一次更新。每次从容量 500,000 的 GPU 环形缓冲区有放回抽 256 条。环境、回放、策略噪声和预热动作种子分别为 37、38、39、40，网络初始化用 37。
- 两层 256 单元 ReLU，tanh 高斯策略含变换雅可比，独立双 Q，目标取较小 Q 减去温度乘对数概率。折扣 0.99，目标软更新系数 0.005。三个 Adam 学习率均为 0.0003，初始温度 0.2，目标熵 −3。自然终止仅用即时奖励，超时用自动重置前末帧继续估值。
- trial.pt 保留审计用的时序、初始权重和更新记录。sac.pt 保留网络、温度、优化器、更新计数、回放内容和两个随机流。只存有效槽位。用相同设备重新构造每次策略动作与更新，再独立加载 checkpoint 对照下一批、确定性动作、损失和更新后网络。此处检验学习器延续，未保存 PhysX 世界状态。
- 汇总见 [summary.json](summary.json)。吞吐分母为 reset 和网络构建后到最后一次更新同步的墙钟时间，包含首次图捕获、日志和审计采集，排除 Kit 启动、落盘和离线复核。训练期间同机运行过单元测试。大文件仅留本机。

## 复现

激活本机 isaaclab 环境后在仓库根目录运行 PowerShell，使用新的输出目录。

~~~powershell
$i = 'E:/Robot/IsaacLab/RL_Bezier_MPC'
$env:PYTHONPATH = "$PWD/src;$i/scripts;$i/source/RL_Bezier_MPC"
$env:OMP_NUM_THREADS = '1'
$out = "artifacts/l2b_$(Get-Date -Format yyyyMMdd_HHmmss)"
python -u examples/train_go2_sac.py --headless --device cuda:0 --out $out
if (!(Test-Path "$out/sac.pt")) { throw "checkpoint missing" }
python examples/audit_go2_sac_training.py $out --device cuda:0
python -m pytest -s -q tests/test_sac.py tests/test_go2_sac.py tests/test_go2_l15d.py tests/test_crawl_tensor.py
~~~

## 本机结果

16,384 条转移中 6,272 条由在线策略采样。1,600 批 MPC，253.81 s，64.55 条转移/s。128 个首回合全部停稳，88 个到位，40 个停稳但未到位。无失败、超时、拒绝或回退，最大支撑漂移 9.793 mm，距离 10 mm 阈值仅余约 0.207 mm。本次自然数据没有超时，截断分支另由单测与 L2-A 验证。

50 次更新共抽取 12,800 条，覆盖 128 行、8,382 个不同身份，含 55 条终止样本和 377 条重置后样本。动作、奖励、末帧和跨步身份核验通过。重构训练与重载后下一步更新精确一致。Actor、双 Q、双目标网络和温度均有变化。

首回合起步均在随机预热阶段。策略接管后的 252 次未起步决策中有 128 次发起摆动，18 至 22 mm 五档分别为 25、29、32、24、18 次。这些新回合尚未完成，88/128 不代表训练后策略到位率。下阶段应独立关闭采样比较固定初态下的训练前后表现，同时记录起步门控、有效选档和超时。
