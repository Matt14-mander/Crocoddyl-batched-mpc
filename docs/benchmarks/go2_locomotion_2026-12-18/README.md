# Go2 Locomotion L0 · 十维动作与并行吞吐

本机 Windows、RTX 4070 Laptop 8 GB，Isaac Sim 4.5、Isaac Lab 452de16fa05、Torch 2.7.0+cu128。MPC 基于 9d608ee，Isaac Lab 集成仓库 RL_Bezier_MPC 9332362。新增文件位于 MPC 仓库，不覆盖四维环境或其 checkpoint。

## 动作语义和复用边界

[AugMPC 原文 IV–VII](https://arxiv.org/html/2603.10878v1) 的高层动作包含六维 twist 与逐足注入请求。这里输入为 [B,10]，顺序为 vx、vy、vz、wx、wy、wz、FL、FR、RL、RR。归一化到 [−1,1]，本地测试速度上限分别为 (0.06,0.04,0.02) m/s 和 (0.12,0.12,0.25) rad/s。每个决策提交一次，负值请求摆动，同足区间重叠拒绝，不同足独立，逐个 MPC tick 移位，单环境重置清空对应计划。四足同时离地只在调度单测中覆盖。台架实测使用单足、前向归一化值 0.03，其他速度为零。

论文默认 30 节点，常规四足 dt=30 ms，Centauro 50 ms。论文平地非 Centauro 摆动 0.6 s、抬高 10 cm。本机物理 200 Hz、Torch Tracking 50 Hz、策略 4 Hz，交替 13/12 次求解，摆动 30 tick、抬高 2 cm。初始 40 节点队列从第 4 节点注入；带转移对照用 80 节点队列、第 45 节点注入。**求解器始终是两节点局部 QP**，使用当前支撑掩码和短期参考。它未联合优化未来接触切换和落足点。

直接模式在当前姿态附近给出短期 twist 和垂向 IK 参考。带转移模式按三足支撑几何预先计算质心转移、抬脚、恢复及回中轨迹，叠加速度指令。支撑参考围绕初始位置，当前只适合原地抬落足。多个请求的轨迹叠加未经稳定性验收。观测为 59 维，含平面误差、状态、支撑掩码、计划摘要、速度参考与传感器载荷。尚未对齐原文的上一解估计、健康指标、历史动作、奖励和终止语义。

## 测量设计

每档独立进程，种子 37，先站立预热 4 次策略决策。CUDA 同步后计时，包含 PhysX、控制、采样、回放与指定的 SAC 更新，排除启动、场景构造及落盘。主表每档 10 次决策即 2.5 s 模拟时间，每个环境按编号轮流分配一个足。记录 1 个抬落足窗口，不代表长时间稳态。每档单次短测，受功耗、调度和首次编译影响。

每次环境批次后有一次 SAC 双 Q、actor 和目标网络更新，批量 16384，从本次短测已采集的样本有放回抽取。三层隐藏层宽度按各网络输入的 60% 取整。固定温度 0.2，折扣 0.99，Adam 3e−4，目标更新 0.005 均为计算基准选择。脚本动作驱动环境，learner 的输出未接管采样。数据高度重复，更新与样本比例随环境数变化。不可据此评估学习效果或外推整轮耗时。

## 结果

| 环境 | 墙钟 s | 策略转移/s | MPC 次/s | 物理步/s | 可用 MPC | 无重置承重恢复 |
|---|---:|---:|---:|---:|---:|---:|
| [8](train8.json) | 19.74 | 4.05 | 50.65 | 202.62 | 1000/1000 | 8/8 |
| [32](train32.json) | 25.75 | 12.43 | 155.32 | 621.28 | 4000/4000 | 32/32 |
| [128](train128.json) | 21.36 | 59.92 | 748.95 | 2995.79 | 16000/16000 | 128/128 |

所有速率均合计环境实例。三档都无终止或超时。[传感器审计](audit.json)检查目标足在摆动掩码下至少一个策略采样点载荷小于 5 N，末帧目标足恢复支撑且四足均高于 5 N。各档保存同名 .pt 回放。显存字段仅统计 Torch 分配，不包含 Kit 全部占用。

[直接注入](n8.json)在 8 个环境各测 8 个决策，每 4 次决策注入一次，共 16 次请求、16 次失败重置，593/800 次求解可用。[预转移对照](prep8.json)每环境 10 个决策、一次请求，1000/1000 次可用。两者均未更新 SAC，且准备时间、参考与请求间隔同时改变。不能用两者估计单一因素的因果效应，也不能从短测比较中推断 SAC 更新加速了仿真。

## 复测

在带 Isaac Lab 和 Go2 资产的 Python 环境中，从本仓库根目录执行。将 INTEGRATION 设为集成仓库根目录。下列为 Linux 命令，输出使用新目录。

~~~bash
python examples/go2_loco_bench.py --headless --device cuda:0 --integration "$INTEGRATION" --envs 8 --steps 8 --output artifacts/l0/n8.json
python examples/go2_loco_bench.py --headless --device cuda:0 --integration "$INTEGRATION" --transfer --envs 8 --steps 10 --output artifacts/l0/prep8.json
for n in 8 32 128; do
  python examples/go2_loco_bench.py --headless --device cuda:0 --integration "$INTEGRATION" --transfer --envs "$n" --steps 10 --updates 1 --batch 16384 --output "artifacts/l0/train$n.json"
done
python examples/go2_loco_audit.py artifacts/l0/train*.json
CUDA_VISIBLE_DEVICES=0,1 python examples/go2_loco_dual.py --integration "$INTEGRATION" --output artifacts/l0_dual --envs 32 128 256 400 --steps 20
~~~

双卡脚本用 torchrun 启动同机两个独立进程，分别指定 cuda:0、cuda:1，预热后等待对方就绪。按两者共同覆盖的完整墙钟区间汇总，另报重叠秒数。每卡 400 即共 800。两份独立 SAC 更新只用于测量资源竞争，未共享回放、梯度或策略。仅本机命令预演与汇总单测通过，未登录服务器。若正式训练单策略，需接入共享 learner 或同步更新和一致的采样预算。

## 后续验收

优先验证前后左右及转向产生实际落足位移、连续多步恢复、目标收敛和接触误差。先测相同请求密度下的准备时间与转移轨迹消融。再比较 4/5/10 Hz、rollout 有效率、分足接触、求解延迟与跨后端迁移。带臂任务复用速度和逐足接口，重新标定载荷、惯量、参考尺度、上肢状态和末端目标，保留固定支撑基线。
