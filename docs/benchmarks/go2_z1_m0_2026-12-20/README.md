# M0 · Go2 + Z1 冻结 G4 与 Solver-Aware SAC

基于 whole-body-mpc 的 86d8c79。在 WSL Ubuntu 22.04 上运行原生 CPU G4，使用 H1 开发集及其版本、模型、文件哈希检查。未打开封存测试集。未改动 G4、步态分支或 GPU 非线性求解分支。

## 复现

重新求解 75 个工况，每次 10.5 s，16 次请求，每次上限 5 次迭代。对照冻结 H1 的 G4 组。

|指标|复跑与归档|
|---|---:|
|任务完成|75/75|
|严格达标|60/75|
|计划接受|1200/1200|
|求解收敛|1174/1200|
|迭代总数|4123|
|修复请求|5|
|q、tau、forces、guidance 最大绝对偏差|各为 0|

[逐工况结果](replay.csv)由独立审计生成。逐请求核对接受、收敛、迭代、修复、保留和 QP 失败等字段，排除墙钟时间。严格标准要求任务完成、足端力裕度至少 3 N、Z1 J3 力矩裕度至少 3 N·m。全部 15 个缺口来自足端力，集中在 255 mm / 3.5 kg、270 mm / 3.25 kg、270 mm / 3.5 kg 各五个偏心位置。最低值见 d270_m3.5_y60，约 0.0263 N。

## 接口及实验边界

- 以 Scaled 为中心，动作依次为 x、y、z、pitch、roll，归一化范围 [-1,1]。本轮初设幅值 5、4、3 mm 和 0.5、0.5 度，每次变化最多对应幅值的一半。使用原 BC 时间包络平移基座和质心，姿态右乘 YX 增量。保留原 TCP 任务、求解预算和验收逻辑。
- 每 0.5 s 发起一次请求，虚拟交付延迟 0.25 s。69 维观测包含 3 个任务参数、5 个基准量、5 个上次限幅残差、49 维状态、时间和 6 个历史反馈量。载荷和偏心为仿真已知量。日志中 action 为策略输出，delta 为限幅后的参考残差，ack 记录已确认计划。回放使用策略输出。仅在回合内连接相邻观测。
- 每步惩罚拒绝、修复、保留、未收敛、迭代、计划 TCP 误差、计划力裕度缺口和动作幅值。终局加入实际完成度、严格达标及两种裕度缺口。权重见 examples/whole_body_env.py。solver_ms 只记录。SAC 来自 locomotion c02077a 的独立副本，使用均匀回放。
- [先导结果](summary.json)中 -2、-1 为零残差对照，均与归档一致，不入回放。种子 38 从 45 个 train 工况有放回抽样，未用 15 个 val、15 个 challenge 工况更新。3 个回合均为 230 mm，共 48 条转移，12 次有限值更新。[首个训练回合](requests.json)保留逐请求观测与奖励。当前只验证训练链路，不能据此推断策略改善困难任务。
- 环境以策略回调串行运行，进程内临时替换 G4 调用入口，不能在同一进程中并发。沿用 H1 完整调度检查，缺失请求将中止。检查点含网络及优化器，不含完整回放池。扩大训练前需处理提前终止并验证多种子配对评估。

## 复跑

在独立工作树根目录执行。需要已有可信的 Phase B Linux 缓存，G4_CACHE 指向含 b-env、b-frozen、phaseb-linux-libs.tar 的绝对路径。只读使用缓存，临时解包目录位于 WSL 共享内存。训练输出需指定新目录。

```bash
set -e
C="${G4_CACHE:?set G4_CACHE}"
L=$(mktemp -d /dev/shm/g4.XXXXXXXX)
tar -xf "$C/phaseb-linux-libs.tar" -C "$L"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=/dev/shm
export PYTHONPATH="$C/b-frozen/src:$C/b-frozen/examples:examples:$L/lib:$L/lib/cmeel.prefix/lib/python3.11/site-packages"
export LD_LIBRARY_PATH="$L/lib/cmeel.prefix/lib"
"$C/b-env/bin/python" -u examples/whole_body_g4_replay.py artifacts/g4_replay
"$C/b-env/bin/python" -u examples/whole_body_g4_audit.py artifacts/g4_replay artifacts/audit
"$C/b-env/bin/python" -u examples/train_whole_body.py artifacts/pilot 3 38
```

审计也可独立在本机 Python 执行。本次使用 Windows isaaclab 环境运行审计与测试，PYTHONPATH 指向工作树 src。

```bash
python -m pytest -q tests/test_whole_body_env.py tests/test_phase_b92f2h1.py
```
