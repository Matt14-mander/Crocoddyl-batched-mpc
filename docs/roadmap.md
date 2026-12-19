# 开发计划与验收条件

## Go2 Locomotion（2026-12-19）

[L0 十维动作和吞吐基准](benchmarks/go2_locomotion_2026-12-18/README.md)提供 Go2 逐足摆动请求、六维速度参考和双卡短测脚本。[L1 逐节点接触与连续落足](benchmarks/go2_l1_2026-12-18/README.md)完成单 Go2 两周期直行验收。[L1.3](benchmarks/go2_l13_2026-12-18/README.md)验证八环境独立落足和重置。[L1.4](benchmarks/go2_l14_2026-12-19/README.md)将平地直行状态机和参考生成张量化，记录 8、32、128 环境的端到端数据。[L1.5-A/B](benchmarks/go2_l15ab_2026-12-19/README.md)在冻结 PhysX 输入上分解独立求解耗时。[L1.5-C1/C2](benchmarks/go2_l15c_2026-12-19/README.md)完成内点法计时与可选 QP CUDA Graph 配对实测。[L1.5-C3](benchmarks/go2_l15c3_2026-12-19/README.md)实现 KKT 分组、跨节点约束检查和完整图重放。[L1.5-C4](benchmarks/go2_l15c4_2026-12-19/README.md)完成批量扩展与长时域拒绝回归。[L1.5-D](benchmarks/go2_l15d_2026-12-19/README.md)通过 128 环境 2 节点 PhysX 两周期验证，10 节点仍有拒绝。[L2-A](benchmarks/go2_l2a_2026-12-19/README.md)完成受限探索和 15360 条转移审计。下一步验证回放与 SAC 更新，再扩展方向变化和随机平面目标。固定支撑的 Go2-Z1 和单 Go2 的动作测试各自验收。

## Go2-Z1 固定支撑操作研究（2026-12-17）

以 Crocoddyl 全身最优控制为主线，保留直接 Bézier 和直接 B 样条。
[第三轮配对实验](benchmarks/go2_z1_body_response_2026-12-17/README.md)已确认身体参考能够改变局部解。
[第四轮 CPU 闭环](benchmarks/go2_z1_loop_2026-12-17/README.md)已确认身体参考传到动力学状态。
[第五轮带载伸臂](benchmarks/go2_z1_load_2026-12-17/README.md)在三个选定工况观察到任务完成收益。
[第六轮能力边界](benchmarks/go2_z1_boundary_2026-12-17/README.md)定位了计划拒收、回退和保持误差的时序。
[第七轮泛化对照](benchmarks/go2_z1_adaptive_2026-12-17/README.md)发现规则提升精度但降低摩擦裕度。下一步统一偏置范围，检验侧向偏心、载荷识别误差与在线反馈收益，单独验证墙钟预算。详见[论文定位和实验计划](go2_z1_phase_b.md)。

从[阶段 A 规划模型对照](standing_arm_phase_a_plan.md)进入
[阶段 B 参考参数化实验及后续开发计划](go2_z1_phase_b.md)。
先用冻结的 W 和相同状态快照判断参考生成方式是否改变限时可用率，再决定动力学约束与求解器反馈各自值得投入多少工作。
阶段 A 的真实预算对照、带臂物理执行与带载验证继续推进。下列单 Go2 路线独立保留。

Go2 接触显式 RL-MPC 的后续实施顺序、Crocoddyl 求解器对齐及实验验收见
[AugMPC 核心方法对齐计划](augmpc_alignment_plan.md)（2026-11-11）。

## M0：契约与基线（本次）

- [x] Python 包、统一 problem/result/backend/controller、可选依赖。
- [x] Torch CPU/CUDA affine LQR、逐环境失败状态和重置。
- [x] 稠密最优解、闭环、CPU/CUDA 和 stream 测试。
- [x] Crocoddyl CPU 参考适配器、对照测试及 CI 任务。
- [x] Tensor bridge、Isaac Lab 接入说明、可复现基准入口。
- [x] 在本机 croco_env 执行参考对照并记录版本与误差（Crocoddyl 3.0.1）。

M0 不等于通用 GPU Crocoddyl 完成；实际执行结果见 validation.md。

## M1：模型抽象与 CPU 非线性 MPC

- [x] 定义批量 dynamics/cost/derivatives 和 state `integrate/diff` 接口。
- [x] 实现 Pendulum 模型，并用有限差分验证 CPU/CUDA 导数。
- [x] 实现 Torch DDP 的 backward/forward pass 原型。
- [x] 修正逐环境收敛、失败和线搜索状态机。
- [x] 验证 DDP 在线性问题上与 LQR 后端一致。
- [x] CPU Pendulum 持续闭环及局部扰动恢复（DDP/FDDP，独立物理 plant）。
- [x] Crocoddyl 非线性 FDDP 数值对照（摆 action、反馈增益、轨迹和迭代预算）。
- [ ] 修正重力符号后的 CUDA 闭环验收。
- [x] 分离全局模型参数与逐环境随机化参数。

当前状态：**M1 正确性基线已冻结**。DDP 数值验收见 `ddp_acceptance.md`；未安装
Crocoddyl 的环境仍会明确跳过外部 oracle。

验收：导数通过有限差分；相同模型、初值、horizon 和容差下对齐轨迹、代价、反馈策略；
覆盖不可行初始轨迹、非正定 Hessian 和预算耗尽。

## M2：批量非线性求解

当前状态：**M2.10 Go2 Torch 模拟器张量用例**。

- [x] backward/forward、逐环境线搜索/自适应正则化、固定迭代预算、失败和冻结 mask。
- [x] controller horizon-shift warm start；局部 reset 同时清除动作与轨迹缓存。
- [x] 分离共享模型与逐环境参数；按 mask 更新物理参数、参考和权重并同步失效缓存。
- [x] FDDP 动态 gap、modified Riccati sweep、逐环境 line search 和可行性语义。
- [x] 建立非线性 FDDP 外部 oracle 测试：相同摆模型、反馈增益、轨迹与预算序列。
- [x] 在本机 croco_env 执行 oracle 并记录版本、数值误差及迭代行为（见 validation.md）。

控制 box 约束需要独立 QP/Box-DDP，最终动作裁剪不等价于受约束最优解。

验收：批量元素与独立求解一致，局部重置不污染其他环境；参考/模型更新不读取陈旧缓存；
CPU/GPU 在明确容差内一致。

## 浮基与足式接触推进

- [x] 四元数 SO(3)、SE(3) 和浮基状态；分离 nx/ndx。
- [x] 切空间 dynamics/cost 契约、自动局部导数基线和流形 residual 代价。
- [x] FDDP 非零 gap 的输出 chart Jacobian；几何与 Pinocchio/Crocoddyl 对照。
- [x] 非欧氏求解、warm start、reset、异常四元数隔离与旧欧氏模型回归。
- [ ] 在 CUDA 环境执行浮基/切空间回归与性能测量。
- [x] 选定宇树 Go2，固定官方 URDF、驱动顺序和足端 frame。
- [x] Go2 CPU 固定接触 KKT 与 Crocoddyl 加速度/接触力/导数 oracle。
- [x] Go2 Torch 批量固定接触离散动力学，并核对积分和导数（CPU）。
- [x] 固定支撑站立 MPC，覆盖扰动恢复与接触残差（独立 CPU plant）。
- [ ] Go2 在 CUDA 实机执行接触/导数/闭环测试与性能测量。
- [x] 固定工作点局部 MPC 的扭矩、法向力与内接摩擦棱锥硬约束；完整非线性可行性检查。
- [x] CPU B=2/T=2、200 周期、20 ms 的预热后测量（不含传感器/plant/IO）。
- [x] 四足固定槽的逐环境支撑掩码，非支撑力为零；腾空动力学与独立 CPU 对照。
- [x] 显式释放/触地事件、质量度量塑性碰撞、单边/摩擦冲量检查及能量门禁。
- [x] 预构建模式控制器、逐环境切换与缓存清理；摆腿姿态目标及独立 plant 切换闭环。
- [ ] 混合模式/切换周期的 20 ms 频率验收，批量模式融合与消除重复候选求解。
- [x] 平地慢速 crawl：COM 转移、单腿连续摆动、移动落足锚点、逐环境相位等待与失败处理。
- [x] walk 逐周期重算精确控制仿射动力学、短时域凝聚 QP、非线性约束门禁及独立 plant 两轮前进。
- [ ] walk 全周期 20 ms 验收；更多速度、方向、地形和扰动范围验证。
- [x] Crocoddyl 四种示例步态适配 Go2：walk/trot/pace/bound，跨整段接触序列的离线 Box-FDDP。
- [x] 逐阶段固定世界锚点、完整目标支撑集碰撞、纯 Tensor 轨迹导出、Torch 批量反馈和约束 QP。
- [x] 四步态逐节点加速度积分/接触力/冲量对照，双环境独立 native plant 闭环与拒绝/重置验证。
- [ ] 在线滚动约束非线性 MPC、接触时序优化、更多步态及离地互补。

已提供 Go2 Torch 批量刚体动力学和四足固定点接触站立 MPC 正确性基线。
局部约束控制器提供平地各支撑阶段的硬接触不等式门禁；新接口支持外部显式接触切换。
新增保守的平地直行 walk 已通过 CPU 独立 plant；一般足式行走、更多 batch/horizon
的延迟分布及硬实时系统保证仍待验证；完整 DDP/FDDP 路径仍为无约束正确性基线。
四步态接触序列离线优化和 Torch 反馈路径已提供；在线滚动非线性步态 MPC 尚待开发。
接口及验收边界见 `floating_base.md`、`go2.md`、`go2_walk.md` 与 `go2_gaits.md`。

## Isaac Lab 接入准备：站立与三足前腿跟踪

- [x] `Go2TrackingMPC` 统一 measured-state/command → torque/result 接口，纯 Torch。
- [x] 四足站立、重心转移、释放 FL、三足支撑空中前腿目标跟踪示例。
- [x] 逐环境失败锁、有限零扭矩输出、显式 episode reset 与支撑锚点保护。
- [x] CPU 任务级验收、可选原生依赖隔离与编译/eager 对照。
- [x] CUDA 验收脚本：动力学/导数、控制、stream、reset、同步调试及 batch 计时。
- [x] 纯 Torch simulator adapter：世界根状态、wxyz/xyzw、body/world 速度、环境原点和关节重排。
- [x] 本机 NVIDIA GPU 运行 adapter 非默认 stream 与 270 周期完整前腿闭环。
- [ ] 在真实 Isaac Lab/PhysX Go2 环境运行张量 adapter 与 reset 生命周期验收。
- [ ] 真实 Isaac Lab 状态/动作适配及物体反作用力、操作足接触控制。

接口与运行命令见 [站立与三足前腿跟踪](go2_tracking.md)。

## M3：原生 C++/CUDA 与性能

先 profile 模型导数、线性代数、Python 调度、分配和同步，再确定内核边界。
通过 Torch dispatcher 注册 CPU/CUDA 算子，遵守 device guard/current stream；
规划 workspace/静态尺寸，之后验证 CUDA Graph。

验收：B=1/32/256/1024/4096、T=10/20/40 和多个 nx/nu/dtype 的延迟分布、吞吐、显存、误差；
记录 CPU 线程数、GPU/驱动及软件版本。保持稠密 oracle 和 Crocoddyl 对照，不预先承诺加速倍数。

## M4：Isaac Lab 真实任务与 RL

先集成 DirectRLEnv，再封装 ManagerBased ActionTerm。明确状态顺序、单位、局部坐标、
控制通道、模型 dt、policy decimation 和 MPC 频率。依次评估 MPC-only、residual RL 和参考策略。

验收：真实 Isaac Sim 上数百环境闭环，reset/timeout 正确；profile 确认无热路径 host round-trip；
记录 episode return、失败率、控制耗时与整体训练吞吐。浮基/接触模型单独核对流形和动力学约定。

## 近期决策

使用 Python/Torch 建立正确性基线，Crocoddyl 保持可选参考依赖。首个机器人已选定宇树 Go2，
已完成固定支撑站立、显式接触事件、平地慢速 walk 和四种示例步态的离线规划/反馈执行，
下一步推进在线滚动步态 MPC、速度/转向接口及全周期性能。
仍需确定 Isaac Lab 版本、任务接口及是否需要可微 MPC。
安装优先兼容模拟器配套环境，不强行升级 Isaac Sim。
