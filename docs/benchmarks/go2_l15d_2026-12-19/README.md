# L1.5-D · CUDA Graph 接入 Isaac Lab

本机 Windows 11、RTX 4070 Laptop、Isaac Sim 4.5、Torch 2.7.0+cu128，locomotion ad0b420 加本次改动，RL_Bezier_MPC 9332362。种子 37，平地，200 Hz PhysX、50 Hz 控制、4 Hz 十维脚本动作。使用 TensorCrawl 和完整 ContactPreviewGraph，FP64，QP 预算 16。沿用 L1.3 物理判据。十维接口只使用前进和逐足请求，目标 36–44 mm。没有执行 SAC 更新。

## 决策

建议 SAC 首次受限采样用 **128 环境、2 节点、完整图、4 Hz 高层、50 Hz MPC**。保留 5 节点对照。128 环境 2 节点在[完整两周期](b128t2full.json)中完成 1024 次落足，最大纵向误差 0.171 mm，最大支撑漂移 9.791 mm，距离上限只余 0.209 mm。预热后 82.40 条转移/s，MPC 均值 27.42 ms，P95 29.17 ms。尚未达到实时控制。先限制动作在已验证范围并测试扰动、单行拒绝及回放缓存归属，暂不开放任意十维探索。

## 8 环境完整回合

| 节点 | 结果 | 落足恢复 | 最大纵向误差 mm | 最大横移 mm | 最低净抬高 mm | 最大支撑漂移 mm | 转移/s |
|---:|---|---:|---:|---:|---:|---:|---:|
| [2](b8t2full.json) | 通过 | 64 | 0.163 | 0.082 | 18.660 | 9.718 | 5.38 |
| [5](b8t5full.json) | 通过 | 64 | 0.159 | 0.084 | 18.654 | 9.724 | 5.14 |
| [10](b8t10full.failure.json) | MPC 拒绝 | 0 | — | — | — | — | — |

成功回合各 117 步、1463 次批量控制、29.25 s 仿真。8 种起摆时刻，tick 100 只重置第 0 行，核对其他行时钟、锚点、接触计划相关缓存、热启动、力和待写力矩。重置后检查旧请求清空。每行完成两轮四足顺序，落足前净抬高至少 10 mm，前移 10–30 mm，连续 3 tick 确认后恢复 20 tick，最终停稳 50 tick。支撑漂移上限 10 mm，纵向和横向容差 4 和 10 mm。每次切换可见窗口随 T−1 变化，完整覆盖下限按每行 16×(T−1) 计算。

10 节点在 tick 125 的高层检查时终止。[整图复跑](b8t10fullrepeat.failure.json)和[普通求解](b8t10fulltensor.failure.json)均在环境 1、tick 121 首次返回 NO_FEASIBLE_CANDIDATE。此行未被重置。尚未区分 QP 不可行与非线性复核违规。冻结快照的可用率不能替代连续闭环。

## 同长度窗口

| 环境 | 节点 | 有效转移/s | MPC 均值 ms | P95 ms | allocated MiB | reserved MiB |
|---:|---:|---:|---:|---:|---:|---:|
| [8](b8t5.json) | 5 | 5.22 | 21.69 | 24.03 | 19.25 | 74 |
| [32](b32t5.json) | 5 | 20.89 | 31.04 | 34.41 | 20.36 | 96 |
| [128](b128t5.json) | 5 | 65.21 | 67.51 | 75.81 | 24.85 | 184 |
| [128](b128t2.json) | 2 | 84.53 | 26.78 | 28.27 | 24.08 | 82 |

各跑 20 步，排除前 5 步及首次捕获，测量 15 步、187 次批量求解。转移/s 为环境数乘测量步数除以同步墙钟时间，包括仿真、状态机、独立重置和检查。MPC 用 CUDA Event 计时。显存为窗口内 PyTorch 峰值，不覆盖 Kit 和 PhysX 自有分配。每组一次，未独占系统。128 环境 2 节点短测比 5 节点吞吐高约 30%。32 和 128 环境的 5 节点仅做短测。

## 复现

在本仓库根目录使用 Isaac Lab 环境，设置 INTEGRATION 为 RL_Bezier_MPC 仓库路径。在新目录串行执行，10 节点预期产生 failure.json，Kit 可能吞掉退出码，需查报告。

~~~bash
export PYTHONPATH="$PWD/src:$INTEGRATION/scripts:$INTEGRATION/source/RL_Bezier_MPC:$PYTHONPATH"
out=$(mktemp -d)
trial() {
  python -u examples/check_go2_l14.py --headless --device cuda:0 --integration "$INTEGRATION" --mode "$1" --envs "$2" --nodes "$3" --output "$out/$4.json" "${@:5}"
}
for b in 8 32 128; do trial graph "$b" 5 "b${b}t5"; done
trial graph 128 2 b128t2
trial graph 128 2 b128t2full --full
for t in 2 5 10; do trial graph 8 "$t" "b8t${t}full" --full; done
trial graph 8 10 b8t10fullrepeat --full
trial tensor 8 10 b8t10fulltensor --full
python examples/audit_go2_l15d.py "$out"
~~~
