# M2.1 · Go2 + Z1 并行求解与单次 RTI

在 whole-body-mpc 的 0199252 上扩展。建议先用 200 ms 重规划、首拍最多 5 次、后续每拍 1 次做同步训练候选，保留 500 ms、平移 3 次对照。物理结果对交付延迟敏感，尚无硬实时保证。

## 闭环证据

[63 条回合记录](episodes.csv) 共 3936 次调度请求。工况按水平距离 mm、载荷 kg 为 (270, 3.5)、(255, 3.5)、(270, 3.25)，无偏心，沿用各自 BC 身体偏置与 phased 五维残差，每 500 ms 更新动作。四足固定接触，持久化 Box-FDDP，24 × 50 ms。沿用 G4 验收和修复，使用普通平移种子，没有额外尾段校正、重试或实际触发的修复。首拍 5 是上限，200 ms 三例实际都用了 2 次。每拍一次的在线原生收敛标志均为假，任务验收与优化收敛应单列。

完成要求原始 G4 报告通过、积分至少 10.4999 s、原任务 TCP 和保持段峰值均 ≤5 mm。严格通过还要求实测足端最小 0.6 Fz − |Fx| − |Fy| ≥3 N，Z1 J3 峰值力矩裕度 ≥3 Nm。表内为完成数 / 严格通过数，每格 3 例。主矩阵 WBC 改为 10 ms 以对齐各周期，计划用时设置 19 ms，实际按仿真时钟在 20 ms 取回，求解后阶段设为 3 ms。所有延迟均为模拟值。

|周期 ms|1→1|5→1|5→2|5→3|
|---:|---:|---:|---:|---:|
|500|0 / 0|0 / 0|0 / 0|3 / 2|
|200|3 / 3|3 / 3|3 / 3|3 / 3|
|100|3 / 3|3 / 3|3 / 3|3 / 3|
|50|3 / 3|3 / 3|3 / 3|3 / 3|

- 原 20 ms WBC、250 ms 计划延迟、260 ms 取回的 500 ms 锚点，1→1 和 5→1 均 0 / 0，3→3 为 3 / 2。主矩阵 500 ms 的 5→1 在 1.0 s 首拒，预测 TCP 6.84～7.24 mm，记录的各类约束违反量为零。跨 10 节点的平移比跨 4 节点需要更大修正是合理解释，未单独隔离原因。增加首拍预算没有改善完成数。
- 200 ms 下 5→1，取回时间 20、100、190 ms 时均完成 3 例，最坏 TCP 分别为 1.120、1.145、1.165 mm，最小摩擦裕度 3.303、3.036、2.768 N。最后一组仅 2 例严格通过，短板为 270 mm、3.5 kg。固定延迟实验未覆盖随机抖动、漏帧和连续超期。三例是确定性对照，不能估计总体成功率。

## 集群

[客户端](../../../examples/go2_z1_hive.py) 复用 [M2.0 锁定版本](../go2_z1_m20/README.md) 的 MPCHive 9791f8b6 和 EigenIPC 7c1c3ecd。独立进程调用 ControlClusterClient._spawn_controller 和自定义工厂，服务端调用 pre_trigger、trigger_solution 和 wait_for_solution。使用 RhcStatus、RemoteTriggerer 和自定义 double 共享矩阵。专用进程管理，整批同步 bootstrap，未接入标准 RobotState/RhcCmds 全套数据、逐环境异步重置、Isaac Lab 或 SAC。每行含轮次、序号、上一拍确认、预算、时间、49 维状态、18 维上一拍力矩和 5 维残差。仅确认并验收的上一拍可用于平移。每进程固定一个载荷与任务。

[实测统计](throughput.csv) 和 [逐批时间](ipc.csv)。WSL Ubuntu 22.04，i9-13980HX，允许 CPU 0–31，未绑核，单线程数学库。重放 200 ms、5→1、20 ms 取回的 3 条输入。串行核对原闭环 120 拍的有效标志、迭代数与预测 TCP（容差 1e-8 mm）。每种规模 3 轮 × 40 拍，按上述工况顺序循环分配固定工况，规模之间任务比例不同。1800 份并行结果与同输入串行重放的 1952 个数逐元素相等，包括状态、控制、四足力和诊断。相同输入重复测量，未验证独立并行闭环累积误差。

|进程|计划/s|P50 ms|P95 ms|P99 ms|超过 200 ms / 117 批|
|---:|---:|---:|---:|---:|---:|
|本地串行|13.70|66.4|117.6|132.9|0|
|1|14.52|64.9|98.0|126.3|0|
|2|23.62|80.9|120.4|149.3|0|
|4|46.04|81.1|120.8|152.4|0|
|8|65.61|119.7|167.2|179.0|1|

在线耗时从提交批次到拿到所有回复，含 IPC 和最慢进程等待，排除初始化、首拍、WBC、仿真和学习。8 进程吞吐为 1 进程的 4.52 倍，最大 220.95 ms。初次试跑 1、2 进程 P95 约 296、401 ms，4 进程创建共享区报错。当时软上限 1024，改为当前 shell 8192 后完整重测。无法将波动归因于某一个因素，表中为完整轮次。建议先测 4 进程同步仿真，记录真实交付年龄、超期降级、端到端有效转移率与裕度，再决定是否扩展。严格裕度在 100 ms 已接近下限。

## 复现

使用 M2.0 的 C 和 L 目录、冻结模型、Python 3.11、Torch CPU 2.2.2、Crocoddyl 3.2.1、Pinocchio 4.0.0。设置 EIPC 和 HIVE 为上游检出根目录。预装 g++、Eigen3、Boost、Python 头文件，向 W 单独安装 Linux multiprocess 0.70.16、dill 0.3.8、psutil 5.9.8。构建脚本封装本机编译步骤。使用全新输出目录，已存在 result.json 会跳过。

```bash
set -e
export C L EIPC HIVE W="$PWD/artifacts/m21_deps"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p artifacts/m21_runtime
cp -r src artifacts/m21_runtime/
cp -r "$C/b-frozen/src/crocoddyl_batched_mpc/assets/." artifacts/m21_runtime/src/crocoddyl_batched_mpc/assets/
export PYTHONPATH="$W:$HIVE:$PWD/artifacts/m21_runtime/src:$C/b-frozen/src:$C/b-frozen/examples:examples:$L/lib:$L/lib/cmeel.prefix/lib/python3.11/site-packages"
export LD_LIBRARY_PATH="$W/lib:$L/lib/cmeel.prefix/lib"
bash examples/build_m21_eigenipc.sh
ulimit -Sn 8192
py="$C/b-env/bin/python"
nice -n 10 "$py" examples/whole_body_m21.py artifacts/m21 all
nice -n 10 "$py" examples/whole_body_m21.py artifacts/m21_trace capture
nice -n 10 "$py" examples/bench_go2_z1_hive.py artifacts/m21_trace
nice -n 10 "$py" examples/whole_body_m21.py artifacts/m21 lag
"$py" examples/whole_body_m21_analysis.py artifacts/m21 artifacts/m21_trace artifacts/m21_report
```

原始轨迹、Linux 依赖和上游代码留在本机。分析脚本和基准含断言，运行时保留 Python 断言。
