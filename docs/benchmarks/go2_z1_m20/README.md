# M2.0 · Go2 + Z1 原生 Box-FDDP 与 AugMPC 并行架构评估

以独立 whole-body-mpc 的 d233d92 为基线。沿用 M1.9 的物理门槛与原生 G4 调度，未修改 M1.9 权重或默认求解器配置。当前建议在小规模 CPU 集群试验中以 **持久化 + 平移 + 最多 3 次** 为首选，以持久化 G4 两次及原 G4 五次作对照。一轮 RTI 在本重规划周期下不能通过。

![闭环与耗时对照](comparison.png)

## 上游接口核对

静态查看以下版本的原始文件，未运行上游控制器。AugMPC 整仓传输超时后改用固定提交的源文件，MPCHive 使用带提交号的源码归档，EigenIPC 使用本机工作树。三者所查许可证均给出 GPL v2 文本，仓库内没有复制第三方实现。尚未验证三者版本组合、编译安装或再分发条件。

| 层 | 已核实入口 | 下一步适配 |
|---|---|---|
| [AugMPC 客户端](https://github.com/AndrePatri/AugMPC/blob/d695aeecd61bed5f19b333b41005d7edb72096b3/aug_mpc/controllers/rhc/hybrid_quad_client.py) | HybridQuadrupedClusterClient._generate_controller(idx) 构造 HybridQuadRhc，max_solver_iter=1 | 保留工厂职责，换成每个环境独立的 Crocoddyl 控制器。现有子类依赖 Horizon、生成代码目录和机器人配置，不可直接换一个 solver 名称。 |
| [AugMPC 服务端](https://github.com/AndrePatri/AugMPC/blob/d695aeecd61bed5f19b333b41005d7edb72096b3/aug_mpc/controllers/rhc/augmpc_cluster_server.py) | robot_name 作为 namespace，区分 cluster_dt 和 control_dt，传关节与接触名 | 本任务先用独立命名空间、18 个关节与 4 个足端，校验名称重排、根姿态四元数和速度坐标系。 |
| [MPCHive 服务端](https://github.com/AndrePatri/MPCHive/blob/9791f8b6215dbb044431cceaa95c4745aa2aadb9/mpc_hive/cluster_server/control_cluster_server.py) | pre_trigger → trigger_solution(bootstrap=False) → wait_for_solution，bootstrap 控制 rti_solve 标志 | 在触发和等待之间推进仿真，检查超时、过期解和批内最慢实例。 |
| [MPCHive 客户端](https://github.com/AndrePatri/MPCHive/blob/9791f8b6215dbb044431cceaa95c4745aa2aadb9/mpc_hive/cluster_client/control_cluster_client.py) | ControlClusterClient._generate_controller；支持 use_core_pool 和 max_controllers_per_pool | 先测单实例独占进程，再测按核分池。实例数、进程数、核心数应分别记录。 |
| [RHController](https://github.com/AndrePatri/MPCHive/blob/9791f8b6215dbb044431cceaa95c4745aa2aadb9/mpc_hive/controllers/rhc.py) | solve_once 读取 reset、trigger、rti_solve 并 ack，_solve 与 _bootstrap 区分滚动与初始化 | 适配 _init_problem、_reset、_update_closed_loop、_solve、_bootstrap 和节点状态/力矩访问器。控制器成功按物理与任务验收判定，独立记录原生收敛标志。 |
| [共享数据](https://github.com/AndrePatri/MPCHive/blob/9791f8b6215dbb044431cceaa95c4745aa2aadb9/mpc_hive/utilities/shared_data/rhc_data.py) 与 [EigenIPC](https://github.com/AndrePatri/EigenIPC/blob/7c1c3ecd08716e61ed164a6e0bb788aa716705ca/EigenIPC/bindings/PyEigenIPC/wrappers/shared_data_view.py) | RobotState、RhcRefs、RhcCmds、RhcPred、RhcStatus。SharedTWrapper 提供 run、synch_all、synch_mirror、NumPy/Torch 镜像及 close | 单独定义末端目标、5 维残差、惯量版本、上一执行力矩、episode/sequence、时间戳和验收诊断。区分同步 CPU 共享内存与 GPU 镜像传输。重置后丢弃历史解，仅使用接收端确认的序列。 |

[论文第 IV 与 VI 节](https://arxiv.org/abs/2603.10878) 的 Horizon iLQR、接触调度与本文的固定支撑 Box-FDDP 有差异。这里仅验证 RTI 计算预算与并行架构的前置条件。

## 实现与审计

- fresh 为冻结 G4 原本的 CachedWholeBodyPlanner，已缓存节点模型，每次重新创建 ShootingProblem 与 SolverBoxFDDP。g4 使用相同热启动及验收，但保持一个 problem、一个 solver，刷新 x0、上一次实际力矩、各节点参考和状态边界。动作模型变更触发重建。若惯性参数被原地改写则显式拒绝，必须重建该实例，不能对动态负载直接沿用旧缓存。
- shift 仅平移接收端已确认的解，补齐末端并覆盖实测初态。rollout 在此基础上使用线性反馈和限幅执行非线性展开。首次无历史时均使用共同参考种子。早期无反馈的开环展开在 270 mm 重载下出现非有限状态，该探索性失败未纳入四组矩阵。简化路径保留 G4 摩擦后修复，无 G4 专有的候选保留步骤。
- PersistentWholeBodyPlanner.rti 创建单次预算实例，调用者提供滚动种子。扫描用等价的 max_iterations=1，包括首次调用。每次均执行原生非线性优化。没有测试初次多迭代后再切一次、部分闭环反馈或更短的重规划周期。
- 24 个 50 ms 运行节点，预测 1.2 s，每 0.5 s 重规划，虚拟交付 0.25 s，16 次请求，10.5 s 仿真。固定载荷与 phased 身体残差，不含估计器、在线换载、SAC 反向传播或 IPC。初始 48 回合为 4 种方法 × 4 个迭代上限 × 3 种工况，另加 8 个单实例复测。完整任务按冻结 G4 判定，严格通过还需最小摩擦裕度 ≥ 3 N、J3 力矩余量 ≥ 3 N·m。
- 270 mm / 3.5 kg 仅串行计时，另外两个工况 255 mm / 3.5 kg、270 mm / 3.25 kg 以 6 进程跑独立轨迹，仅用于闭环统计。fresh/5、g4/5、g4/2、shift/3 各有 3 轮串行数据，其余仅 1 轮。计时含第一个请求。repeat 改变运行顺序，不重复计入完成率。
- [14 对轨迹](parity.csv) 的 q、tau、forces、guidance 逐元素相等。另以相同初值、上一力矩和变化目标交替回放，预热两对后 [20 对单迭代](replay.csv) 的状态、力矩与接触力在绝对容差 1e−9 内一致。回放同时检查预算变化重建与惯量变更拒绝。回放的是小位移匹配输入，不包含 G4 轨迹修正和仿真。单次中位数 47.50 → 33.42 ms，构建 12.38 → 2.74 ms，求解器初始化 1.17 → 0.005 ms，非线性迭代 18.57 → 18.15 ms。

## 主要结论

[汇总](summary.csv) 中 p50、p95、mean、above250 对应原始规划调用区间（ms 或次数），含参考增量、种子修正、求解、验收和修复，未含外层生成窗口、平移和导出。wall 与 cpu 为回合级中位秒数，包含仿真和记录。各内层计时有嵌套，不能直接求和。[请求明细](requests.csv) 和 [回合明细](episodes.csv) 保留全部样本。

| 方案 | 完成 / 严格（各 3 例） | 规划 P50 / P95 ms | 单实例回合中位 s |
|---|---|---|---|
| fresh 5 | 3 / 2 | 264.2 / 364.8 | 12.84 |
| g4 5 | 3 / 2 | 221.6 / 390.5 | 10.98 |
| g4 2 | 3 / 2 | 164.4 / 234.9 | 10.77 |
| shift 3 | 3 / 2 | 65.2 / 89.1 | 8.17 |
| rollout 3 | 2 / 2 | 110.2 / 177.2 | 9.54 |

1. 一次预算下 12 个工况组合全部失败。G4 在第 4 次请求首次拒收，shift 与 rollout 在第 3 次，首次 TCP 峰值 5.36–7.24 mm，已超 5 mm 门槛。1 次不是当前 500 ms 重规划下的常规路径。2 次 G4 完成 3/3，简化路径均为 0/3。
2. shift 3 在三组工况中 48 次计划全部接受。最难工况仅 6/16 次报告收敛，但 TCP 峰值约 1.303 mm，最小摩擦裕度 2.118 N，与原 G4 五次预算的 2.118 N 接近，均达不到严格的 3 N。没有通过放宽门槛增加成功数。
3. 从 fresh 5 到 shift 3，规划中位数改善约 4.05 倍，整回合仅 1.57 倍，包含预算与启动方式变化。原 G4 平均规划 260.86 ms，其中准备 163.86 ms、求解 64.14 ms。单改持久化不能消除准备开销。失败回合包含回站行为，不宜按耗时排序。
4. shift 3 每回合外层规划引擎平均 1.81 s，WBC 3.15 s，仿真积分 0.74 s。按每回合 16 条转移计算，仅规划引擎就约 113 ms/条；加 WBC 约 310 ms/条。把仿真搬到 GPU 后仍有显著 CPU 开销。串行规划区间 0/48 超过 250 ms 不能保证集群交付期限。尚无 MPCHive、Isaac Lab 实测或实时性结论。
5. 下一步测 1、2、4、8 实例的触发到 ack、P95/P99、有效转移/s、按核 CPU 时间和 WBC 负担。先比较 shift 3、g4 2 与 fresh 5，再用更短重规划和完整 bootstrap 单独检验 RTI。500 ms 一次跨过 10 个节点，不能将结果外推到每次移动 1 个节点的设置。

## 复现

在分支根目录使用 M1.9 的 WSL Python 3.11 环境、Crocoddyl 3.2.1 和 Pinocchio 4.0.0。使用当前提交的 src 与 examples，模型资产使用 M1.9 冻结副本，避免 Windows 换行改变原始 URDF 的 SHA256。C 指向已有缓存，L 指向解压的 phaseb-linux-libs。输出目录需为新目录，已有 profile.json 的回合会跳过。

```bash
mkdir -p artifacts/m20_runtime
cp -r src artifacts/m20_runtime/
cp -r "$C/b-frozen/src/crocoddyl_batched_mpc/assets/." artifacts/m20_runtime/src/crocoddyl_batched_mpc/assets/
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/artifacts/m20_runtime/src:$C/b-frozen/src:$C/b-frozen/examples:examples:$L/lib:$L/lib/cmeel.prefix/lib/python3.11/site-packages"
export LD_LIBRARY_PATH="$L/lib/cmeel.prefix/lib"
for mode in serial stress repeat; do
  nice -n 10 "$C/b-env/bin/python" examples/whole_body_m20.py artifacts/m20_new "$mode"
done
nice -n 10 "$C/b-env/bin/python" examples/whole_body_m20_replay.py artifacts/m20_new/replay.json
python examples/whole_body_m20_analysis.py artifacts/m20_new artifacts/m20_report
python examples/plot_whole_body_m20.py artifacts/m20_report
```

后处理仅需项目 Python、NumPy 和 Matplotlib。原始轨迹在本机 artifacts/m20，未提交上游仓库、原始轨迹或本地依赖。
