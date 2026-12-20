# M2.2 · 四实例反馈闭环与五维 SAC 先导

基于 whole-body-mpc 的 1471258。每个原生 G4 仿真进程独立运行 WBC、积分和轨迹验收，发送自己的 49 维状态与上一拍执行的 18 维力矩。四个 MPCHive 控制器各持有一个持久化 Crocoddyl OCP。共享输出扩展为 2565 个 double，增加末节点力、25 个节点的加速度和原生收敛标志。接收侧重新验证初态、动力学与足端锚点。使用 270 mm / 3.5 kg、255 mm / 3.5 kg、270 mm / 3.25 kg 和第一工况的独立副本。

## 原生结果

[按回合汇总](episodes.csv) · [逐请求记录](requests.csv) · [训练曲线数据](train.json)

|批次|完成|严格通过|接收/请求|超期|最低摩擦裕度 N|最坏 TCP mm|
|---|---:|---:|---:|---:|---:|---:|
|先收包再准备参考窗口|0/4|0/4|50/159|77|0.008|287.920|
|接收侧并行准备参考窗口|4/4|4/4|160/160|0|3.048|1.163|
|单行重置和延迟注入|4/4|2/4|159/160|1|2.947|1.173|
|在线 SAC|4/4|2/4|157/160|1|2.653|1.150|

沿用 M2.1 完成要求，严格组另需摩擦裕度 ≥3 N 和 J3 裕度 ≥3 Nm。每组仅一批，调度负载不同，表中结果不能用于估计独立成功概率、优化加速比或学习收益。失败后未跟踪任务也会产生很大的整段 TCP 峰值。

- 200 ms 重规划，10 ms WBC，首拍最多 5 次，正常 1 次，上拍未确认时最多 2 次。控制器保留最后确认的解，拒绝过期轮次、错序和未知确认号。调度采用同步批屏障，空行不求解。单行重置不要求其他实例重启，但可能让它们等待。
- 计时从整批提交到各进程完成 Guidance 导出，包含求解、通信、最慢实例等待和导出。接收端参考窗口从发送本行后即可准备。计时不含凑批、策略更新、仿真、WBC 或提交前已完成的准备。P50/P95 按各行在线请求计，排除首拍及人工延迟。并行准备组各行 P95 为 132.1～135.2 ms。
- 仿真使用虚拟时钟，将每次实测耗时映射到控制拍，首拍预先等待完成并在第一个 10 ms 取回。在线超过 200 ms 的包丢弃，按 200 ms 通知失败，已返回的晚包不再使用。这是同步等待后的超期筛选，没有在 200 ms 强行中断求解进程。MPCHive 传输失联另有超时，不能保证硬实时。
- 故障组第 0 行执行 8 次后从新轮次重新建模，表中只统计重置后完整回合。其他三行继续从原序号推进。第 1 行第 11 次请求人为增加 220 ms，接收端拒绝，第 12 次从第 10 次确认解恢复并通过。自动审计逐拍验证确认序号，其他行没有读入重置行状态的通信路径。
- 在线 SAC 为 69 维观测和 5 维动作。动作在 phased 基线附近增加 ±1、0.8、0.6 mm 和 ±0.1、0.1 度的小残差。反馈含上次确认、规划验收、迭代数、预测摩擦裕度、预测 TCP 和批求解延迟。奖励使用确认、预测误差、耗时、摩擦不足和动作代价。原生每行只有 39 个相邻状态对，末拍无下一次实测请求，不拼接重置状态。156 条转移中有 153 条上拍获确认，32 次更新。两次拒解和一次超期均保留。目标为验证采样和参数更新，未做独立策略胜率测试。

## 复现

沿用 [M2.1 环境](../go2_z1_m21/README.md) 和同一工作树。确保当前 examples 排在历史脚本之前。WSL 使用独立临时目录存放 CPU Python、Linux 库和冻结模型，以避免跨文件系统动态库加载阻塞。工作树下均使用新目录，勿覆盖已有轨迹。以下 py 指向该 Linux Python 3.11。

```bash
ulimit -Sn 8192
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nice -n 10 "$py" examples/whole_body_m22.py artifacts/new22/baseline serial
nice -n 10 "$py" examples/whole_body_m22.py artifacts/new22/overlap
nice -n 10 "$py" examples/whole_body_m22.py artifacts/new22/fault stress
nice -n 10 "$py" examples/whole_body_m22.py artifacts/new22/train train
"$py" examples/whole_body_m22_analysis.py artifacts/new22 artifacts/new22_report
```

原生 checkpoint 和 replay 在本机 artifacts/m22/train/pilot.pt。原始轨迹及依赖不入库。

## Isaac Lab 独立小规模训练

[PhysX 逐行复核](physx.csv) · [SAC 更新](physx_train.json)

Windows Isaac Sim 4.5 + Isaac Lab CPU PhysX 和 WSL 并行 Hive 通过单次运行专用目录交换 NumPy 数组。四行均为 270 mm、3.5 kg，初始位姿相同，独立随机动作。使用 18 个驱动关节的浮动基模型，固定关节合并，保留惯量，移除视觉和需外部网格的碰撞体，关闭自碰撞。映射实际关节名、xyzw 和机体系速度。初始状态与力矩来自 M2.1 的 capture。物理步长 2 ms，每次 100 步，使用前馈力矩和关节 PD，未移植原生 WBC。等待 MPC 时暂停仿真，因此该组不能用作实时性能、原生接触裕度或整段 G4 任务完成率的证据。

1. 初版只扣除 22 mm 足底半径，第二拍足端竖直偏差约 1.43 mm。初始支撑球心在小腿局部 x 方向偏移 −2 mm，初始小腿俯仰 −0.8 rad。原点高度增加 2 sin(0.8) mm 后，第二拍竖直偏差降至微米量级。未放宽锚点门槛。
2. 第六腕关节在统一关节增益下速度接近正负 3.14 rad/s 交替，第三拍拒绝。将 Z1 末两轴跟踪增益单独设为 (50, 1.2) 和 (12, 0.15)。中间调试轮在跨系统文件读取时遭遇短暂权限错误，已加重试。
3. 最终轮每行两段，各 12 拍。96 条唯一转移，88 拍通过规划验收，8 次终止，16 次 SAC 更新。第 12 拍输入足端漂移 1.374～1.405 mm，超过 1 mm，预测 TCP 峰值只有 0.565～0.707 mm。每次失败后使用初始力矩度过当批余下的仿真步，保留失败罚分和重置前状态。独立加载检查点核对身份、终止、回执、下一状态及模型参数有限性。8 次失败发生在 2.2 s 的请求，未到达完整任务末端。下一步用球心及接触点速度、滑移与摩擦力区分滚动和滑动，评估接入原生 WBC。

先在 WSL 和 Windows 两端准备相同的新输出路径，启动下列两个入口，首份状态在 150 s 内写出。Windows 使用本机 Isaac Lab Python 并设置 PYTHONPATH=src。

```bash
# WSL
"$py" examples/whole_body_m22_bridge.py artifacts/new22/lab 24
# Windows
python examples/whole_body_m22_isaac.py --headless --device cpu --out artifacts/new22/lab --steps 24
# WSL, after both checkpoints and done.npy are present
"$py" examples/whole_body_m22_physx_audit.py artifacts/new22/lab artifacts/new22_report
```

本机最终轮位于 artifacts/m22/m22lab7。Kit 在输出后关闭阻塞，已定向结束该进程。WSL 外层命令返回 1，日志显示 SAC 保存完成，独立检查点审计退出 0。后加的 Kit 关闭超时诊断尚未用完整仿真复测。不要以单个进程的退出码代替数据审计。
