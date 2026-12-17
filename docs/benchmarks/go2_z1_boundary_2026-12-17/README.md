# Phase B6 · 固定支撑操作能力边界

在冻结的 Crocoddyl Box-FDDP 闭环中，30 cm 带 1.5 kg 随身体参考偏置从 −61 mm 调至 −62 mm，从失败转为通过。切换对规划验收和交接逻辑敏感，只代表当前仿真离散采样的结果。

## 配对设计

沿用[第五轮同步任务](../go2_z1_load_2026-12-17/README.md)。世界系前伸同时下移 10 cm，姿态固定，4–5 s 保持，8 s 回到起点，再观察 2.5 s。全程在 TCP 刚接 8 cm 均质立方体，规划、WBC 与执行模型参数匹配。基准允许全身 IK。偏置同时加在质心和基座的名义 X 参考上，实际位移由闭环决定。

主网格用直接 Bézier、移位热启动、5 次迭代上限。3 个距离 × 9 档载荷 × 4 档偏置共 108 回合，另有 13 回合专门检查切换、B 样条与预算。每格一次，含失败和 4 次提前终止。2 Hz 重规划，规定 250 ms 交接延迟，未考核真实墙钟。保持全部原物理门槛，要求执行满 10.5 s、原任务控制采样峰值和保持段单独采样误差均不超过 5 mm。

![主网格](boundary.png)

| 最大已通过载荷 | 0 mm | −30 mm | −60 mm | −90 mm |
|---|---:|---:|---:|---:|
| 20 cm | 2 kg | 3 kg | 3.5 kg | 4 kg |
| 25 cm | 1 kg | 1.5 kg | 2 kg | 2.5 kg |
| 30 cm | 0 kg | 0.5 kg | 1 kg | 1.5 kg |
| 完成组合数 | 9/27 | 13/27 | 16/27 | 19/27 |

0 kg 表示仅空载通过。4 kg 为扫描上限。所有边界均为离散观测，未插值。25 cm 从 3 kg 起、30 cm 从 2 kg 起，四个候选都失败。不能据此判定物理不可达。未模拟真实抓取、载荷偏心、碰撞和硬件限制。

## 30 cm 带 1.5 kg 的失败链

![关键窗口](timeline.png)

1. **规划验收**。−60 mm 时 3.50 s 和 4.50 s 两次请求的最大动力学缺陷分别为 0.03987 和 0.05761，高于 1e−6。两次计划均未验收。首次请求规划端摩擦违规为零。第二次请求晚于首次误差峰值。
2. **交接与回退**。前一计划覆盖到期，4.21 s 采样到回站，4.27 s 恢复交接。4.41 s 时实际末端相对原任务误差为 6.351 mm，引导相对任务偏差为 5.386 mm，末端跟踪引导的误差仅 0.994 mm。三项是向量模长，不可直接相加。保持段另一采样网格记录 6.354 mm。仅监控低层跟踪会漏掉原任务失败。
3. **接触与力矩**。以 0.6 Fz − |Fx| − |Fy| 为摩擦裕度。4.255 s 首次低于 −1e−5 N，4.29 s 右后足最低 −0.000837 N。法向力范围 11.06–103.45 N，允许 2–200 N。臂、腿峰值关节力矩占限额 52.5%、33.8%。未见力矩饱和。执行端接触超差出现在首次拒收之后，不能解释为首次拒收的直接原因，亦不足以证明实际打滑。
4. **提高预算**。−60 mm 的 3.50 s 请求用 70 次迭代收敛，缺陷降至 1.47e−13，但规划摩擦超差 1.527e−6 N，超过 1e−6 N 验收容差。全程验收 15/16，首次回退与峰值仍在。判定对容差敏感，保留原阈值。−90 mm 在两种预算下均通过。

| 偏置与方法 | 5 次验收数 | 原任务峰值 mm | 最小摩擦裕度 N | 保持期基座平均前移 mm |
|---|---:|---:|---:|---:|
| BC −60 | 14/16 | 6.351 | −0.000837 | 25.47 |
| BC −61 | 14/16 | 6.357 | −0.000796 | 24.69 |
| BC −62 | 16/16 | 0.895 | 0.581 | 23.97 |
| BC −65 | 16/16 | 0.908 | 0.956 | 21.63 |
| SC −65 | 16/16 | 0.928 | 0.836 | 21.62 |
| BC −90 | 16/16 | 1.015 | 3.892 | 2.60 |
| SC −90 | 16/16 | 1.042 | 3.938 | 2.58 |

## 对自适应控制与 RL 的约束

固定 −90 mm 和事后逐格选择绝对值最小的通过偏置均覆盖同一批 19 个组合。后者的原任务峰值均值从 0.884 降至 0.634 mm，但跨回合最小摩擦裕度从 2.688 降至 0.143 N。事后查表使用了任务结果，不能作为留出集成绩。当前网格没有显示自适应方法能超越固定 −90 mm 的覆盖率。

- **基线与数据**。保留零偏置、固定 −90 mm 和训练集查表。用 [lookup.csv](lookup.csv) 作为粗网格离线标签，空值表示本候选集没有通过解，不能填为零偏置。完整结果见 [episodes.csv](episodes.csv)，含原始失败标签和力矩、摩擦、求解诊断。b6fine 与 b6focus 是事后局部细扫，单独报告。
- **观测与动作**。先用目标位移、估计载荷和任务相位选择标量偏置。再加入上一时刻已到达的验收、缺陷、接触裕度、剩余计划覆盖时间。后续动作应连续过渡，避免瞬时跳变。禁止使用本回合未来的峰值、最终结果或真实未知质量作为观测。
- **评价**。先检查硬约束和完整执行，记录原任务误差、摩擦裕度和回退时长，再评估求解代价。按完整距离与载荷组合分组，先冻结规则，再测试未采样的 22.5、27.5 cm 及中间质量、偏心和估计误差。分别消融求解器反馈、动力学投影与热启动。尚未开展 RL 训练。

## 复现

使用上一轮 Linux 环境，冻结 df33f2e，设置 PYTHONPATH 指向 .cache/b-frozen/src 和 .cache/b-frozen/examples，并保留原生依赖路径。BLAS、OMP、MKL 各单线程。运行目录需无同名输出。归档保留所有配置、模型、逐请求 JSON、接触摘要以及重点工况的 NPZ 和时序 CSV。其余完整 NPZ 在本地 artifacts 下。

~~~bash
.cache/b-env/bin/python examples/go2_z1_loaded_loop.py --workers 8 --output artifacts/b6grid --distances 300 250 200 --masses 1.5 0 1 2 2.5 3 3.5 4 --cases BC:0:shift:5 BC:-30:shift:5 BC:-60:shift:5 BC:-90:shift:5
.cache/b-env/bin/python examples/go2_z1_loaded_loop.py --workers 8 --output artifacts/b6half --distances 300 250 200 --masses 0.5 --cases BC:0:shift:5 BC:-30:shift:5 BC:-60:shift:5 BC:-90:shift:5
.cache/b-env/bin/python examples/go2_z1_loaded_loop.py --output artifacts/b6focus --distances 300 --masses 1.5 --cases BC:-65:shift:5 BC:-70:shift:5 BC:-75:shift:5 BC:-80:shift:5 BC:-85:shift:5 SC:-90:shift:5 BC:-60:shift:100 BC:-90:shift:100
.cache/b-env/bin/python examples/go2_z1_loaded_loop.py --output artifacts/b6fine --distances 300 --masses 1.5 --cases BC:-61:shift:5 BC:-62:shift:5 BC:-63:shift:5 BC:-64:shift:5 SC:-65:shift:5
.cache/b-env/bin/python examples/go2_z1_boundary_trace.py artifacts
.cache/b-env/bin/python examples/go2_z1_boundary.py artifacts artifacts/b6report
~~~

只复核归档时，以下命令使用 NumPy 和 Matplotlib，绘图需安装脚本列出的任一中文字体。

~~~bash
python examples/go2_z1_boundary.py docs/benchmarks/go2_z1_boundary_2026-12-17 artifacts/b6audit
python examples/go2_z1_boundary_plot.py artifacts/b6audit
~~~
