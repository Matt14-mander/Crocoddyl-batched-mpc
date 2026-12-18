# L1 单 Go2 逐节点接触预览与连续落足

## 稳定版本与双线协作

应用线保留 `locomotion`，稳定标签为 `locomotion-l1-v1`。用
`git rev-parse "locomotion-l1-v1^{commit}"` 获取稳定版本提交。
下方 PhysX 记录来自 `92d1233526ed94465cccd3c63a1ccf229d7581c1`。
稳定版新增契约入口和逐行缓存清理。复测覆盖 8 行错峰接触、批次排列、
独立 reset、异常输入、旧入口和逐节点重放，未重跑 8 个 PhysX 环境。

非线性求解器线可独立引入契约提交 `52c8071b152980d7660e5e0706bef8b38830f8fd`。
该提交仅包含 [Go2ContactProblem](../../../src/crocoddyl_batched_mpc/contact_problem.py)，
不依赖 Isaac Lab 或局部 QP。两条线分别维护自己的求解器和测试，未来再统一后端。

应用侧调用 `result = mpc.solve(problem, x0)`，兼容原有 `compute`。
局部 QP 使用同一设备上的 float64 张量，接触掩码为 bool。每行对应一个环境。
基座位置和足锚点均已扣除环境原点，采用世界轴，四元数 xyzw，基座速度在机身系。
关节与足按 FL、FR、RL、RR 排列，每腿 hip、thigh、calf。长度、时间、角度单位为 m、s、rad。

| 输入 | 形状 | 含义 |
|---|---|---|
| x0 | [B,37] | 实测初态，独立于参考第零帧 |
| reference | [B,T+1,37] | 含终端帧的状态 |
| acceleration | [B,T,18] | 浮基及关节广义加速度参考 |
| contact_mask | [B,T,4] | True 表示该区间支撑 |
| anchors | [B,T,4,3] | 每段连续支撑保持不动，重新接触时更新 |
| dt | 正浮点数 | 各行共享的节点间隔 |

调用方负责保持输入在求解期间不变。执行前检查 `result.usable`，
只采纳可用行的 `result.action`。环境复位时传入布尔向量 `mpc.reset(rows)`，
同时清空应用侧对应行的请求队列及锚点。接触力诊断如需跨 reset 保存，须提前复制。

Windows，RTX 4070 Laptop，Isaac Sim 4.5，Torch 2.7.0+cu128。集成仓库 go2-torch-integration 9332362，MPC 从 locomotion-l0-v1 分出，种子 37。单次平地脚本实验，未训练策略。

## 结果

[PhysX 原始记录](physx_5_2.json) 采用 4 Hz 决策、50 Hz MPC、200 Hz 物理步。站稳后取基座初值，左后、左前、右后、右前重复两轮，期间不重置。8 次请求顺序与实测落足一致。每足至少一次在另三足承重时卸载并抬高 10 mm，回落高度差不超过 5 mm，连续 3 次四足承重确认落地后，以实测 XY 更新该足锚点。每次均恢复 20 tick 承重。各次恢复时相对起摆前的足端前移为 15.01–19.46 mm。

| 指标 | 实测 |
|---|---:|
| 目标 / 最终前移 | 40 / 39.869 mm |
| 横移 | −0.080 mm |
| 最大支撑漂移 FL / FR / RL / RR | 8.085 / 8.492 / 9.287 / 9.675 mm |
| 可用控制 / 总请求 | 1363 / 1363 |
| 包含接触变化的求解窗口 | 64 |
| 连续停稳 | 50 tick |
| 循环墙钟 | 222.77 s |

漂移按每段支撑相对落足锚点的最大三维距离计算，上限 10 mm。右后足余量仅 0.325 mm。终点容差纵向 4 mm、横向 10 mm，停稳窗口要求全足承重，线速度 ≤0.01 m/s、角速度 ≤0.04 rad/s、最大关节速度 ≤0.10 rad/s、前向位置跨度 ≤1 mm。计时包含首次建图、仿真、Python 验收和设备同步，期间另有测试运行。约 27.25 s 仿真耗时 223 s，不能据此声称实时控制或推断训练吞吐。

## 求解和动作范围

ContactPreviewMPC 接收 [B,T,4] 接触掩码和 [B,T,4,3] 锚点。每节点在当前实测状态按该节点接触集合构造动力学和接触力映射，用半隐式积分把各节点力矩耦合进同一个 QP。T=5 时每行 60 个力矩变量，预测 100 ms。逐节点施加力矩与摩擦约束，按顺序用非线性动力学复算状态、力和关节限制。不可用行清空热启动并返回零动作，验收立即失败。可用包含预算耗尽但通过复核的解。按软着陆处理，无碰撞冲量优化。未来足序和落点为给定参考，未做离散接触搜索或全非线性 SQP。

数值对照固定初态、参考和前四节点，只改变末节点左前足支撑。CPU/CUDA 检查首步力矩发生变化、摆动足零力、非线性重放、逐行重置及异常输入隔离。flight_preview 单测覆盖 L0 队列至逐节点参考和锚点的转换。

物理实验复用 FixedCrawlEnv 的质心转移、IK、触地预压及实测门控。输入 [vx,vy,vz,wx,wy,wz,FL,FR,RL,RR]，仅 vx 和逐足负值请求激活。vx 按 0.06 m/s 上限和名义四步 9.6 s 映射到 20 mm 步幅。转移与实测等待延长周期，不验收速度跟踪。首周期逐步指定足序，第二周期要求同序逐足请求，禁止重叠。观测用 37 维状态。自由注入、全向 twist、批量多步 PhysX 和学习策略另行验收。

## 复测

在 Isaac Lab 环境从 MPC 仓库根目录运行，INTEGRATION 指向集成仓库根目录。检查 PASS 和本次新生成的 JSON，因为 Kit 退出码可能掩盖 Python 异常。

~~~bash
python -m pytest -q tests/test_contact_preview.py tests/test_locomotion.py tests/test_go2_walk.py tests/test_go2_tensor_adapter.py tests/test_go2_tracking.py
python examples/check_go2_l1.py --integration "$INTEGRATION" --headless --device cuda:0 --cycles 2 --horizon 5 --output artifacts/l1/physx_5_2.json
~~~
