# N5.4.1–N5.4.3 · 动态 CUDA Graph、静态接触约束缓存与 LU 同步

[单节点结果](nodes.csv) · [约束缓存](schedule.json) · [Profiler 统计](activity.csv) · [同步来源](sites.csv) · [候选块](block.json) · [完整周期](cycles.csv)

**建议把动态 Graph 保留为可选的候选动力学后端。** 在本机 6 环境测试中，6 个步长的候选评估中位耗时下降约 79%。包含 FDDP、SQP 方向、QP、线搜索和首控应用的完整周期，4 QP 配对加速比中位数为 1.16 倍，8 QP 触地为 1.39 倍。后者仅一次测量。完整 MPC 尚未捕获为单张图，默认执行路径保持原样。

## 端到端配对实验

[上一阶段](../go2_n53_n54_2026-12-19/README.md) 的第 3 窗口状态和热启动缓存作为公共起点。RTX 4070 Laptop，PyTorch 2.7.0+cu128，FP64，Walk、Trot 各 0、1.5、3 kg，摩擦系数 0.6，法向力下界参数 1 N，10 节点、20 ms 步长。两版都开启节点与冲击合批、完整复用、6 步长并行和静态缓存。交替运行顺序，仅普通版的 4 QP 分支推进下一窗口。CUDA 同步墙钟覆盖完整求解和一步应用，不含首次准备、缓存复制和写盘。

| 窗口 | 预算 | 普通候选 | Graph 候选 | 加速比 |
|---|---:|---:|---:|---:|
| 3 触地 | 4 | 13.98 s | 12.65 s | 1.11× |
| 4 离地 | 4 | 18.87 s | 15.07 s | 1.25× |
| 5 摆动 | 4 | 17.57 s | 15.14 s | 1.16× |
| 3 触地 | 8 | 29.28 s | 21.00 s | 1.39× |

- 三个 4 QP 窗口累计 50.43 → 42.86 秒，减少 15.0%。Graph 中位周期 15.07 秒，仍约为 20 ms 的 753 倍。单次计时会受机器负载、时钟和次序影响。
- 每版 24/24 个环境窗口均有可执行新解，恢复 36 步，无 QP 失败或缓存回退。120 个接受步长全部一致，约束违反量差为 0。两次触地实验末次 QP 内部迭代计数均有变化，单行最大差 1 次。
- 首控最大绝对差 1.95e−6 N·m，接触力最大绝对差 7.24e−6 N，下一状态分量最大绝对差 1.76e−7。两版同进程共用已预热的图池，不能由周期峰值显存直接推断 Graph 额外空间。尚未进行 Graph 分支独立长闭环、双卡或 Isaac Lab 验证。

## N5.4.1 动态输入

[ContactGraph](../../../src/crocoddyl_batched_mpc/models/go2_graph.py) 固定每个输入的形状、精度、设备与缓冲地址，重放前写入状态、力矩、空间惯量、支撑掩码和锚点，含冲击时同时写入目标接触。返回张量复制出图池。下表计时包含输入更新和结果复制，图构建单列。6 行为六个环境，36 行为同等于六个环境乘六个候选的微基准规模。

| 行数 | 单节点模式 | 普通执行 | 动态 Graph | 加速比 | 构建含预热 |
|---|---|---:|---:|---:|---:|
| 6 | 连续积分 | 39.18 ms | 3.63 ms | 10.79× | 390 ms |
| 6 | 含冲击 | 68.14 ms | 8.32 ms | 8.19× | 371 ms |
| 36 | 连续积分 | 42.17 ms | 5.54 ms | 7.61× | 241 ms |
| 36 | 含冲击 | 72.10 ms | 9.41 ms | 7.66× | 369 ms |

每种配置按 9 组输入轮换执行普通、LU 分块、Graph 三条路径。分别改变速度、力矩、躯干点质量（增加 0.75 kg），再切换落足阶段、支撑和锚点，最后回到初始输入。逐项验证更新确实改变输出且旧结果未被覆盖。四种配置下相对普通路径的状态、接触力以及适用时的冲量和冲击前速度最大绝对差均为 0。计时为这九次的中位数。

## N5.4.2 约束缓存

在 [RollingMPC](../../../src/crocoddyl_batched_mpc/models/go2_rolling.py) 上按全局时间构建一次不可变计划的约束模板。窗口切片包含末端卸载和净空，事件索引转回窗口局部时间。每次求解有独立的统计字典，配置、计划和约束版本变更触发重建。25 个合法偏移的力界、摩擦面、支撑掩码、冲击约束、净空、速度和力矩界均逐项零差异。

- 只测求解器构建时，中位时间 35.43 → 0.39 ms。首次预计算 87.36 ms，25 个窗口含一次准备累计 890.47 → 96.65 ms。
- 另一次连同窗口创建的 Profiler 探针中，359 个内核降为 0，54 次标量回读和 22 次复制相关同步均消失。查表仍有 CPU 工作。统计保留采样结束的主动同步。
- 模板依赖不可变接触计划。请在 inference_mode 外构建计划，以便检查张量版本。修改机器人几何、时间步、接触拓扑时应重建计划及控制器。载荷变化的单节点实验不代表在线切换整段任务参考的验证。

## N5.4.3 分块 LU 和候选路径

36 行含冲击的单节点原本有 2 次设备同步和 2 次流同步，均落在 LU 分解中。仅将 30×30 KKT 求解及冲击 LU 按每块 12 行拆分，运动学维持原批量，保留主元、info 和异常行处理。本机分块执行及图重放均只有一次实验结束的主动同步。12 是本机验证过的选择，其他设备和软件版本需复测。单独分块时 36 行含冲击的中位耗时由 72.10 增至 75.25 ms，其主要用途是支持图捕获。

额外将逐节点 Graph 接入多步长候选。按环境和步长展开，沿时序重放积分或冲击图，控制代价和约束评分仍使用 PyTorch，原顺序接受逻辑不变。首次含建图的候选块为 1038.75 ms。预热后 5 对变化控制量，普通版 781.05 ms，Graph 164.46 ms，约 4.75 倍。状态、接触力、代价、违反量、归一化指标的最大绝对差约为 1.09e−12。此处没有捕获整个 10 节点计算图。

## 接入与复现

```python
controller = RollingMPC(
    plan, limits, methods, horizon=10, node_chunk=10, batch_events=True,
    trial_mode="cached", alpha_chunk=6, cache_schedule=True, graph_candidates=True,
)
```

每个控制器使用固定 CUDA 流，图缓冲只用于前向候选，同一实例不可并发重放。首次调用有建图成本。单候选与导数路径保留原计算。单独启用缓存可将 graph_candidates 设为 False。

使用支持 CUDA 的项目环境，从仓库根目录运行。下列目录须为新建实验目录。原始 Chrome 时间线仅保存在本机实验目录。

```powershell
$env:PYTHONPATH="$PWD/src"
$env:OMP_NUM_THREADS="1"
New-Item -ItemType Directory -Path artifacts/n541_repeat
Copy-Item docs/benchmarks/go2_n53_n54_2026-12-19/landing.json,docs/benchmarks/go2_n53_n54_2026-12-19/meta.json artifacts/n541_repeat
python -m examples.go2_n541 artifacts/n541_repeat
python -m examples.go2_n542 artifacts/n541_repeat
python -m examples.go2_n543 artifacts/n541_repeat
python -m examples.go2_n54_graph_summary artifacts/n541_repeat/graph54
python -m pytest -q tests/test_go2_n541.py tests/test_go2_n53.py tests/test_go2_n52.py tests/test_go2_rolling.py tests/test_go2_impact.py tests/test_go2_recovery.py
```
