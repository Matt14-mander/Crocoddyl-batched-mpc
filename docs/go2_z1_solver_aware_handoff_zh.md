# Go2 + Z1 论文开发交接

## 给接手对话的第一条任务

请从最新 locomotion 提交建立独立集成工作树，保持 topic/nonlinear-mpc 和 G4 源文件不动。先做固定支撑的 G4 请求适配器、零残差回放和求解日志核对，随后接入五维残差 SAC。第一份交付请给出配对回放表、请求与执行的对应关系、失败样本和实际采样速度。通过后再扩大训练规模。现有 locomotion 工作继续独立推进。

**本轮冻结范围**为 GPU 非线性求解器 N0–N5.9 和通用接口 N6.0–N6.1。代码固定在 [fe3f65a](https://github.com/Matt14-mander/Crocoddyl-batched-mpc/commit/fe3f65a5fdf506178d0662b57395a2063a64d3fb)，其后的交接提交只增加本文。冻结按项目约定执行，未配置 GitHub 保护规则。保留本分支供对照，暂不整支合并。以下训练、移动操作步骤是后续建议，尚未实施。

| 入口 | 交接时版本 | 用途 |
|---|---|---|
| main / whole-body-mpc | 86d8c79 | 固定支撑 Go2 + Z1 CPU 基准与 H2 归档 |
| locomotion | e9f044c | 目标驱动 crawl、PhysX、SAC、执行周期回放 |
| loco-manipulation | 3330a9c | 早期快照，缺少后续 locomotion 进展 |
| topic/nonlinear-mpc | fe3f65a 代码 | Go2 GPU 数值参考、导数优化与通用接口 |

工作树间共同起点 92d1233。与交接时 locomotion 的合并预检在 `models/go2_hybrid.py` 和 `qp.py` 发现冲突，均位于 `src/crocoddyl_batched_mpc/`。先在目标分支检查已有实现，按需移植和回归，避免覆盖另一条线的接触模型或改变训练行为。需要复现实验时按提交取代码并检查 Git LFS 数据，旧分支名 codex/nonlinear-mpc 停用。

## 一、已完成的工作与证据边界

| 阶段 | 可查证成果 | 使用边界 |
|---|---|---|
| [N0](benchmarks/go2_n0_2026-12-18/README.md) / [N3.1](benchmarks/go2_n31_n4_2026-12-18/README.md) | 冻结 Crocoddyl 3.2.1 数值基准，20 个单步探针的线搜索步长与正则化一致 | 限指定问题和可选单步路径，不能推断任意 OCP 等价 |
| [N4](benchmarks/go2_n42_n44_2026-12-19/README.md) / [N4.8](benchmarks/go2_n48_2026-12-19/README.md) | 时变接触、触地冲击及导数、物理约束恢复、滚动 MPC | Go2 预设接触计划，无 Z1 关节 |
| [N5.7](benchmarks/go2_n57_2026-12-19/README.md) / [N5.8](benchmarks/go2_n58_2026-12-19/README.md) | CUDA Graph、节点合批、IPM 预算与结构化 QP，32/64 环境连续滚动 | 6 种标称工况重复填充。QP 残差衡量局部子问题，不能替代全身任务成功率 |
| [N5.9](benchmarks/go2_n59_2026-12-19/README.md) | 同节点复用触地前状态和速度导数。32 环境同轮 16.29 → 19.27 环境步/s，优化组 640/640 新解 | 20 个在线窗口、0.4 s 标称仿真。该吞吐不能用作 G4 或 Isaac Lab 训练速度 |
| [N6.0–N6.1](n60_n61_model_boundary.md) | BatchedActionModel、AutoDiffDynamics、DDPProblem.from_actions，14 状态/7 控制的解析与自动微分对照 | 七轴独立积分器仅验证接口。真实机械臂动力学、通用约束装配和任意 URDF 后端仍待开发 |

## 二、哪些模块可以直接用

| 位置 | 直接复用方式 | 需要另做的工作 |
|---|---|---|
| [G4 H1 入口](../examples/go2_z1_b92f2h1.py)、[窗口闭环](../examples/go2_z1_b92f2g_window_loop.py)、[联合修正](../examples/go2_z1_b92f2g_window.py) | 用 configuration 和 execute 复现冻结对照，沿用 episode 的请求、确认、修复和验收逻辑 | H1 入口锁定脚本哈希与动作，不能直接当在线 Gym 环境。新建适配层，单独记录配置，保留原校验 |
| [locomotion SAC](https://github.com/Matt14-mander/Crocoddyl-batched-mpc/blob/e9f044c/src/crocoddyl_batched_mpc/sac.py) | SAC 策略、双 Q、温度、checkpoint 和 Replay 容器 | 显式设置 obs 维度、actions=5。首轮用均匀采样，复核任务特定分层规则。重新训练，不能直接载入移动策略权重 |
| [目标跟踪](https://github.com/Matt14-mander/Crocoddyl-batched-mpc/blob/e9f044c/src/crocoddyl_batched_mpc/goal_tracking.py) 与 [周期归因](https://github.com/Matt14-mander/Crocoddyl-batched-mpc/blob/e9f044c/src/crocoddyl_batched_mpc/cycle_sac.py) | 借用相对目标表示、周期边界和执行归因方法 | 重新定义带臂质量惯量、接触、停止与交接条件，先验证带臂行走 |
| [动作层](../src/crocoddyl_batched_mpc/action.py)、[动力学](../src/crocoddyl_batched_mpc/dynamics.py)、[问题构造](../src/crocoddyl_batched_mpc/ddp_problem.py) | 可用于单独建立 Torch OCP、验证 Jacobian 和求解轨迹 | 仅在需要 GPU 对照时迁移，首轮 G4 训练无需引入 |
| [Go2 滚动器](../src/crocoddyl_batched_mpc/models/go2_rolling.py)、[QP](../src/crocoddyl_batched_mpc/models/go2_qp.py)、[接触装配](../src/crocoddyl_batched_mpc/models/go2_condense.py) | 参考新解/后备分开计数、同输入审计及消融办法 | 不直接接 Z1。37/36/12 维度、四足槽位、力矩行偏移、图布局均需重新核对 |

## 三、G4 冻结协议与第一阶段验收

以 [H1 配对归档](benchmarks/go2_z1_b92f2h1_2026-12-18/README.md) 为功能参照。原生 WSL 环境、依赖、LFS 和输入文件按归档恢复。先运行 `python -m pytest -q tests/test_phase_b92f2h1.py` 检查归档，再实际重放有代表性的原成功和修复工况。归档测试通过不等于在线轨迹已复现。

- 固定支撑，Scaled 五维身体参考，G4 联合修正，单次 Box-FDDP 最多 5 次迭代。每回合 10.5 s、16 次计划请求，虚拟交付延迟固定 250 ms。250 ms 是延迟，不能直接当策略周期。
- 开发集为 230/255/270 mm × 1/2.25/2.75/3.25/3.5 kg × 横向偏心 −60/−35/0/35/60 mm。保持 B9.1 独立测试集封存。先按工况分组做开发集训练与验证，避免同一工况的不同窗口跨集合。
- 完成要求原验收通过、执行满回合、TCP 峰值与保持误差均 ≤5 mm。严格通过再要求执行最小摩擦裕度 ≥3 N 且 J3 最小力矩余量 ≥3 N·m。用原分析脚本的裕度定义。
- Scaled 5、Scaled 50、G4 5 的完成数依次为 70、75、75，严格通过均为 60/75。G4 有 1200/1200 接收和 1174/1200 记录收敛。首要研究问题是能否改善其余 15 个工况，并保住已有 60 个严格成功工况。
- [H2-C3](benchmarks/go2_z1_b92f2h2c_2026-12-18/README.md) 属于另一个自适应计算方案。75 个开发工况有 11/1200 次请求实际耗时超过 250 ms。首次学习固定 H1 G4，C3 后续单独消融。虚拟延迟成绩不得写成实时运行成绩。

## 四、Solver-Aware SAC 的最小闭环

1. **搭环境。** 新建独立的环境和 worker，保持原求解器、足锚点、验收门与修正逻辑不变。先做每回合一个动作的参考搜索，若没有时序决策就按上下文优化报告。进入 SAC 前改为在可更新参考的请求边界决策，保持 TCP 任务不变，显式处理参考连续性。
2. **动作。** 先以 Scaled 动作为中心，五轴顺序为 bias、y、height、pitch、roll。记录 mm、度与 SI 的唯一转换点。用归一化残差加上基准，再按已有参考范围、变化率和安全约束投影。零残差应复现基线，投影改变时单独记账。先不同时学习曲线控制点、步态和求解预算。
3. **观测。** 任务相对位姿、可测负载信息、机身和关节状态、TCP 偏差、上一参考、剩余阶段、已确认计划年龄与在途请求。求解器特征只用决策时已返回的接收、迭代、修复、约束裕度和耗时。字段不存在时用缺失掩码，不能把 GPU IPM 的 KKT 当成 G4 输出。真值载荷和偏心若不可感知，仅作分组标签或特权对照。
4. **归因。** 以 episode_id、request_id、plan_id 串接提交、交付、确认、生效和结束。按真实决策边界存 obs/action/reward/next_obs/terminated/truncated/identity，动作保存策略实际提交的残差，另存投影结果及执行计划。延迟下保留在途动作信息，拒绝和沿用旧计划都计入回报。不能把旧计划的跟踪收益错记为尚未交付的新动作。变时长折扣需在训练目标中显式处理。
5. **目标。** 首先保持任务完成和硬约束，再奖励严格成功，惩罚 TCP 误差、摩擦与 J3 裕度缺口、参考突变、拒绝、修复及实际超时。所有项先按物理尺度归一化。记录未加权分项，避免靠不动、频繁沿用旧计划或提前终止得高分。
6. **训练顺序。** 零残差 → 有界随机残差 → 小规模 SAC → 多种子训练。零残差先核对逐请求参考、初态、计划选择、执行轨迹和 75 个回合标签。测 CPU worker 吞吐、队列长度、P95 和超时率后再确定并发数。冻结脚本使用进程内补丁，避免共享线程并发。双 GPU 不会自动解决 CPU 求解瓶颈。

## 五、移动操作与论文对照

先跑“目标接近 → 停稳并确认四足支撑 → 更新足锚点和坐标变换 → 固定支撑 G4 操作 → 保持 → 收臂”。带臂行走先锁定收臂姿态并验证质量、惯量和碰撞。切换时用实测基座、关节、速度、上一力矩和接触状态初始化，清空不兼容缓存。目标从世界系变换到当前基座系，保留世界系 TCP 目标。接近失败、未停稳、操作不可行、超时分别记录。失败时执行已验证的安全保持或退出逻辑，不沿用失配轨迹。

第一版是分阶段移动操作。持续行走中伸臂需要另行验证时变接触、全身耦合与动量，不能从固定支撑结果推断。分别报告到达率、到达后操作成功率、全流程成功率，后者分母包含接近失败。

同初态、同目标、同预算、同扰动做配对对照。保留固定 −90 mm、规则基线、Scaled 5、G4 5、普通 SAC + G4 和 Solver-Aware SAC + G4。Scaled 50 单列高预算参照。分别去掉求解器观测、求解器奖励，最后再比较直接 Bézier 与直接 B-spline。固定偏置与规则必须使用相同其余轴和可比任务域。报告逐工况胜负、严格成功保留/新增/丢失数、最差裕度、TCP 误差、真实时延与失败原因。按工况和训练种子统计，不把同回合请求当独立样本。只有冻结策略与评估协议后才开启独立测试。

**暂停项**包括通用 URDF 后端、真实七自由度跨模型对照、N6.2 通用 SQP 和专用 CUDA 内核。除非论文明确主张 GPU 全身 MPC，否则不把它们作为 G4 操作 RL 的依赖。
